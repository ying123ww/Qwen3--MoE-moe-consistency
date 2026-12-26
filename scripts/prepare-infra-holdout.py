"""Reserve new DAPO prompts without using performance results to choose them."""
import hashlib
import json
import os
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'slime'))
from slime.utils.data import Dataset, read_file, _build_messages
from slime.utils.processing_utils import load_tokenizer
import torch

source=Path(os.environ['DAPO_JSONL'])
hf=os.environ['QWEN3_MODEL_DIR']
output=root/'slime/alignment_a_preparation/gpu_runs/infra-e05-holdout-hgx05-20261021-01'
output.mkdir(exist_ok=False)
assert hashlib.sha256(source.read_bytes()).hexdigest()=='cc9c39c2aa19177abe9464741e121cf4cac90fd25484ef3cdf86535101e3a5b6'
tokenizer=load_tokenizer(hf,trust_remote_code=True)
data=Dataset(str(source),tokenizer=tokenizer,processor=None,max_length=511,
             prompt_key='prompt',label_key='label',seed=1234,apply_chat_template=True)
data.shuffle(0)
selected=data.samples[:40]
selected_text={s.prompt for s in selected}
selection_ids=tokenizer([s.prompt for s in selected],add_special_tokens=False)['input_ids']
recorded=[json.loads(line) for line in (root/'slime/alignment_a_preparation/gpu_runs/infra-e03-pairs-hgx05-20261021-01-p1-ref/metrics/workload.jsonl').read_text().splitlines()]
for i,row in enumerate(recorded):
    prompts=[tokens for tokens in selection_ids[i*4:(i+1)*4] for _ in range(2)]
    assert hashlib.sha256(json.dumps(prompts).encode()).hexdigest()==row['prompt_sha256'],('Cannot reconstruct selection inputs',i)
print('SELECTION_40_PROMPTS_RECONSTRUCTED_EXACTLY',flush=True)
raw=list(read_file(str(source)))
bins={'short':[],'medium':[]}
seen=set()
for index,record in enumerate(raw):
    if index<1000:
        continue
    messages=_build_messages(record,'prompt',True,None)
    original=tokenizer.apply_chat_template(messages,tools=None,tokenize=False,add_generation_prompt=True)
    if original in selected_text:
        continue
    prompt=tokenizer.apply_chat_template(messages,tools=None,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    tokens=tokenizer(prompt,add_special_tokens=False)['input_ids']
    key='short' if 48<=len(tokens)<=127 else 'medium' if 256<=len(tokens)<=383 else None
    digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    if key is None or len(bins[key])>=32 or digest in seen:
        continue
    seen.add(digest)
    bins[key].append((index,record,dict(source_line_index=index,token_length=len(tokens),token_sha256=digest,
                                       default_template_sha256=hashlib.sha256(original.encode()).hexdigest())))
    if all(len(values)==32 for values in bins.values()):
        break
assert all(len(values)==32 for values in bins.values()),{k:len(v) for k,v in bins.items()}
chosen=[entry for pair in zip(bins['short'],bins['medium']) for entry in pair]
path=output/'reserved-prompts.jsonl'
path.write_text(''.join(json.dumps(record,ensure_ascii=False)+'\n' for _,record,_ in chosen))
manifest=dict(passed=True,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              selected_original_prompts=40,selection_reconstruction_matches_all_10_recorded_batches=True,
              heldout_prompts=64,semantic_prompt_overlap_with_selection=0,
              bins={key:len(values) for key,values in bins.items()},prompts=[info for _,_,info in chosen],
              dataset=str(path),dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              sampling_seed=4321,workload='w1-eos',reward='diagnostic',
              apply_chat_template_kwargs=dict(enable_thinking=False),
              iterations=10,gate_versions=3,warmup=5,formal=5,
              acceptance='Only after selection-series acceptance; all numerical gates, matched C/O trajectories and no median iteration regression',
              scope='Unselected short/mixed-prompt natural-EOS proxy, max response128/context512; no stateful-Adam or learning-quality claim',
              cuda_initialized=torch.cuda.is_initialized())
assert not manifest['cuda_initialized']
(output/'prepared-input.json').write_text(json.dumps(manifest,indent=2)+'\n')
(output/'prepare-source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:v for k,v in manifest.items() if k!='prompts'}),flush=True)
