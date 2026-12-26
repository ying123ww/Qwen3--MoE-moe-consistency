"""GPU lifecycle complement; synthetic update does not count as real P13 RL updates."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/'slime/alignment_a_preparation/gpu_tools'))
import p12_experiment as experiment
from graph_lifecycle_hooks import KEY


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--variant',choices=experiment.VARIANTS,required=True);args=parser.parse_args()
    experiment.environment(args.variant);experiment.base.allow_full_configuration(args.run,'C')
    import torch,sglang
    from inference_benchmark import FROZEN,flush_cache_until_idle
    config=experiment.configure(experiment.base.base_config(),args.variant,args.run/'graph-evidence')
    config['forward_hooks'].append(dict(name='p13-lifecycle',target_modules=['model'],before_cuda_graph_capture=True,hook_factory='graph_lifecycle_hooks:install',config=dict(output_dir=str(args.run/'lifecycle'))))
    samples=torch.load(FROZEN,map_location='cpu',weights_only=False)['samples'];prompts=[list(map(int,s['tokens'][:-int(s['response_length'])])) for s in samples]
    engine=sglang.Engine(**config)
    def control(value):
        from sglang.srt.managers.io_struct import SetInternalStateReq
        replies=engine.loop.run_until_complete(asyncio.wait_for(engine.tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={KEY:value})),timeout=180))
        if not replies or not all(replies):raise RuntimeError('Lifecycle control failed')
    def greedy():
        flush_cache_until_idle(engine)
        output=engine.generate(input_ids=prompts,sampling_params=dict(temperature=0,max_new_tokens=16,ignore_eos=True),return_logprob=True,logprob_start_len=-1)
        data=[]
        for x in output:
            pairs=x['meta_info']['output_token_logprobs'];lp=torch.tensor([p[0] for p in pairs],dtype=torch.float32)
            if len(pairs)!=16 or not torch.isfinite(lp).all():raise RuntimeError('Invalid lifecycle probe logprobs')
            data.append(dict(tokens=[int(p[1]) for p in pairs],bits=lp.view(torch.int32).tolist()))
        return data
    try:
        flush_cache_until_idle(engine);engine.generate(input_ids=prompts[:3],sampling_params=dict(temperature=0,max_new_tokens=2,ignore_eos=True))
        baseline=greedy();control(1)
        path=args.run/'lifecycle/addresses-size-4-rank-0.json';addresses=json.loads(path.read_text())
        name=next(k[len('weight:'):] for k in addresses if k.startswith('weight:') and k.endswith('layers.0.input_layernorm.weight'))
        from safetensors import safe_open
        checkpoint=Path(config['model_path']);index=json.loads((checkpoint/'model.safetensors.index.json').read_text())
        with safe_open(checkpoint/index['weight_map'][name],framework='pt',device='cpu') as handle:original=handle.get_tensor(name)
        modified=(original.float()*1.03125).to(original.dtype)
        result=engine.update_weights_from_tensor([(name,modified)],load_format='direct',flush_cache=True)
        if not isinstance(result,tuple) or not result[0]:raise RuntimeError('Synthetic tensor API update failed')
        updated=greedy();control(1)
        if updated==baseline:raise RuntimeError('Synthetic update did not change observed model behavior')
        control(2);recaptured=greedy();control(1)
        if updated!=recaptured:raise RuntimeError('Old graph did not read updated weight values')
        flush_cache_until_idle(engine);engine.release_memory_occupation(tags=['weights','kv_cache','cuda_graph'])
        engine.resume_memory_occupation(tags=['weights'])
        # Default non-backed weights are discarded: restore the full checkpoint
        # before KV wake, then reapply the synthetic diagnostic change.
        restored=engine.update_weights_from_disk(config['model_path'])
        if not isinstance(restored,tuple) or not restored[0]:raise RuntimeError('Full checkpoint restoration failed')
        modified_again=engine.update_weights_from_tensor([(name,modified)],load_format='direct',flush_cache=True)
        if not isinstance(modified_again,tuple) or not modified_again[0]:raise RuntimeError('Diagnostic weight reapplication failed')
        engine.resume_memory_occupation(tags=['kv_cache','cuda_graph'])
        woken=greedy();control(1)
        if woken!=updated:raise RuntimeError('Sleep/wake changed unchanged updated model')
        control(3);control(2);recovered=greedy();control(1)
        if recovered!=updated:raise RuntimeError('Storage replacement recapture changed unchanged values')
        (args.run/'results.json').write_text(json.dumps(dict(complete=True,synthetic_update_only=True,baseline=baseline,updated_old_replay=updated,recaptured=recaptured,woken=woken,replacement_recovered=recovered,scope='GPU mechanism complement, not real optimizer/fullNCCL/3x1024 RL proof'),indent=2)+'\n')
    finally:engine.shutdown()


if __name__=='__main__':main()
