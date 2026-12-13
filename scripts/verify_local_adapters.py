"""Verify saved best-adapter files in the ORIGINAL local project ZIP, without extracting."""
import argparse
import hashlib
from pathlib import Path
import zipfile

NAMES = [f'exp{i:02d}_{p}_{d}_{c}' for i,(p,d,c) in enumerate(
    [(p,d,c) for p in ('lab','voc') for d in ('dir','inst') for c in ('excl','incl')],1)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path); args=parser.parse_args()
    hashes={}
    with zipfile.ZipFile(args.archive) as z:
        entries=z.infolist()
        for name in NAMES:
            suffix=f'results/qwen/{name}/seed_42/best_adapter/adapter_model.safetensors'
            candidates=[i for i in entries if i.filename.endswith(suffix)]
            if len(candidates)!=1:
                raise RuntimeError(f'{name}: expected one adapter, found {len(candidates)}')
            info=candidates[0]; prefix=info.filename[:-len('adapter_model.safetensors')]; parent=prefix[:-len('best_adapter/')]
            for f in ('adapter_config.json','tokenizer_config.json','tokenizer.json'):
                if prefix+f not in z.namelist(): raise RuntimeError(f'Missing {prefix+f}')
            for f in ('test_metrics.json','best_model_metrics.json','training_history.csv','run_metadata.json','experiment_config.json'):
                if parent+f not in z.namelist(): raise RuntimeError(f'Missing {parent+f}')
            h=hashlib.sha256()
            with z.open(info) as f:
                while chunk:=f.read(8*1024*1024): h.update(chunk)
            hashes[name]=h.hexdigest()
            print(f'{name}: {info.file_size:,} bytes | CRC OK | SHA256 {hashes[name]}')
    for i,j in [(4,5),(6,7)]:
        a,b=NAMES[i],NAMES[j]
        print(f'{a} vs {b}: identical SHA-256: {hashes[a]==hashes[b]}')
    print('All eight adapter entries read successfully. This is a file integrity check, not model inference.')

if __name__=='__main__': main()
