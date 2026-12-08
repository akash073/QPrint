"""Seed 42 device-disjoint Phi-4-mini-instruct QLoRA multiclass classification."""
from __future__ import annotations
from types import SimpleNamespace
import json
import random
import inspect
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score)
from sklearn.model_selection import train_test_split, GroupShuffleSplit

FEATURES = [
    "execution_time_sec",
    "cpu_usage_pct",
    "cpu_clock_mhz",
    "ram_usage_pct",
    "memory_footprint_mb",
    "cpu_energy_kwh",
    "ram_energy_kwh",
    "total_energy_kwh",
    "cpu_cores_used",
]
TARGETS = ['circuit_type', 'n_qubits']
assert not set(FEATURES) & set(TARGETS)


def read_folder(root, name):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    frames = []
    for p in sorted(root.rglob('*.csv')):
        header = set(pd.read_csv(p, nrows=0).columns)
        if not set(TARGETS) & header:
            print(f'[{name}] Skip unrelated CSV: {p}')
            continue
        required = set(FEATURES + TARGETS + ['sample_index'])
        if not required <= header:
            raise ValueError(f'{p}: missing columns {sorted(required-header)}')
        df = pd.read_csv(p, low_memory=False)
        if df.empty:
            continue
        if df[TARGETS + ['sample_index']].isna().any().any():
            raise ValueError(f'{p}: missing target or sample_index')
        df['circuit_type'] = df['circuit_type'].astype(str).str.strip()
        q = pd.to_numeric(df['n_qubits'], errors='raise')
        if not np.isfinite(q).all() or (q < 1).any() or (q % 1 != 0).any():
            raise ValueError(f'{p}: invalid qubit count')
        df['n_qubits'] = q.astype(int).astype(str)
        for c in FEATURES:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['source_file'] = str(p.resolve())
        rel = p.relative_to(root)
        if len(rel.parts) < 2:
            raise ValueError(f'{p}: expected a device subfolder')
        df['device_folder'] = rel.parts[0]
        df['dataset_name'] = df['dataset'].fillna('unknown').astype(str) if 'dataset' in df else 'unknown'
        if 'model_type' not in df: df['model_type'] = 'unknown'
        frames.append(df)
        print(f'[{name}] {p}: {len(df)} rows')
    if not frames: raise ValueError(f'No usable CSVs in {root}')
    df = pd.concat(frames, ignore_index=True, sort=False)
    return df.drop_duplicates(subset=[c for c in df if c != 'source_file']).reset_index(drop=True)


def audit(train, test):
    for key in ['device_folder', 'unique_device_id', 'device_short_id']:
        if key in train and key in test:
            overlap = set(train[key].dropna()) & set(test[key].dropna())
            if overlap: raise ValueError(f'Device overlap in {key}: {overlap}')
    keys = FEATURES + TARGETS
    overlap = set(pd.util.hash_pandas_object(train[keys], index=False)) & set(pd.util.hash_pandas_object(test[keys], index=False))
    if overlap:
        print(f'WARNING: {len(overlap)} identical telemetry/target signatures across devices; inspect for duplicate collection.')
    print('Evaluation is device-disjoint, not necessarily image-disjoint.')


def split_train_validation(train, seed, fraction):
    # Keep all circuit/qubit measurements of the same sample together.
    groups = train['dataset_name'].astype(str) + '|' + train['sample_index'].astype(str)
    splitter = GroupShuffleSplit(n_splits=100, test_size=fraction, random_state=seed)
    best = None
    for ti, vi in splitter.split(train, groups=groups):
        tr, va = train.iloc[ti], train.iloc[vi]
        if any(set(tr[t]) != set(train[t]) or set(va[t]) != set(train[t]) for t in TARGETS):
            continue
        score = abs(len(va)/len(train)-fraction)
        for t in TARGETS:
            dist = train[t].value_counts(normalize=True)
            score += (va[t].value_counts(normalize=True)-dist).abs().sum()
            score += (tr[t].value_counts(normalize=True)-dist).abs().sum()
        if best is None or score < best[0]: best = (score, ti, vi)
    if best is None: raise ValueError('Cannot split sample groups with all classes in training and validation')
    return train.iloc[best[1]].reset_index(drop=True), train.iloc[best[2]].reset_index(drop=True)


class FeatureFormatter:
    """Train-only robust scaling. No test-data calibration or label-derived statistics."""
    def fit(self, df):
        x = df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medians = x.median(axis=0).fillna(0.0)
        q25 = x.quantile(.25); q75=x.quantile(.75)
        scales = (q75-q25).fillna(0.0)
        # Use a unit denominator for constant or near-constant features.
        self.scales = scales.where(scales>1e-15, 1.0)
        return self

    def format(self, row, task):
        entries=[]
        for key in FEATURES:
            value = row[key]
            if pd.isna(value) or not np.isfinite(float(value)):
                desc='missing'
            else:
                z = (float(value)-float(self.medians[key]))/float(self.scales[key])
                z = float(np.clip(z, -100, 100))
                desc=f'{z:+.3f}'
            entries.append(f'{key}={desc}')
        # Consistent fixed syntax avoids extremely small scientific-notation strings.
        return (f'Predict {task} from resource telemetry. Values use training-only median/IQR.\n' + '; '.join(entries))

    def save(self, path):
        Path(path).write_text(json.dumps({
            'features':FEATURES,
            'medians':{k:float(self.medians[k]) for k in FEATURES},
            'iqr_scales':{k:float(self.scales[k]) for k in FEATURES},
        },indent=2),encoding='utf-8')


def metric_row(y, pred, labels, name):
    return {'group': name, 'n_samples': len(y),
            'accuracy_pct': 100*accuracy_score(y,pred),
            'balanced_accuracy_pct': 100*balanced_accuracy_score(y,pred),
            'macro_precision_pct': 100*precision_score(y,pred,labels=labels,average='macro',zero_division=0),
            'macro_recall_pct': 100*recall_score(y,pred,labels=labels,average='macro',zero_division=0),
            'macro_f1_pct': 100*f1_score(y,pred,labels=labels,average='macro',zero_division=0),
            'mcc': matthews_corrcoef(y,pred), 'kappa': cohen_kappa_score(y,pred)}


# ============================================================
# JUPYTER CONFIGURATION: edit these values, then Run Cell
# ============================================================
TRAIN_DIR = Path("dataset_splits/seed_42/train")
TEST_DIR = Path("dataset_splits/seed_42/test")
OUT_DIR = Path("phi4_mini_circuit_qubit_results/seed_42")
PREPARE_ONLY = False  # True = verify CSVs without loading the LLM
SEED = 42
EPOCHS = 3.0
LEARNING_RATE = 2e-4
MAX_LENGTH = 256
VAL_FRACTION = 0.20
MODEL_ID = "microsoft/Phi-4-mini-instruct"


def main():
    import gc
    random.seed(SEED); np.random.seed(SEED)
    train = read_folder(TRAIN_DIR, 'TRAIN')
    test = read_folder(TEST_DIR, 'TEST')
    audit(train, test)
    tr, val = split_train_validation(train, SEED, VAL_FRACTION)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        classes = sorted(tr[target].unique(), key=int if target == 'n_qubits' else str)
        if len(classes) < 2: raise ValueError(f'{target}: fewer than two training classes')
        for name, df in [('train', tr), ('validation', val), ('test', test)]:
            print(target, name, df[target].value_counts().to_dict())
        if PREPARE_ONLY:
            task_dir = OUT_DIR / target
            task_dir.mkdir(parents=True, exist_ok=True)
            FeatureFormatter().fit(tr).save(task_dir/'train_feature_scaler.json')
            continue
        run_task(target, classes, tr.copy(), val.copy(), test.copy())
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    if not PREPARE_ONLY:
        pd.concat([pd.read_csv(OUT_DIR/t/'metrics.csv') for t in TARGETS], ignore_index=True).to_csv(OUT_DIR/'all_task_metrics.csv', index=False)


def run_task(task, classes, tr, val, test):
    args = SimpleNamespace(out_dir=OUT_DIR/task, seed=SEED, epochs=EPOCHS,
                           lr=LEARNING_RATE, max_length=MAX_LENGTH, model_id=MODEL_ID)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    label2id = {label:i for i,label in enumerate(classes)}
    for df in (tr,val,test):
        # Unseen test labels are retained for honest evaluation, but not passed into model loss.
        df['target'] = df[task].map(label2id).fillna(-1).astype(int)
    fmt = FeatureFormatter().fit(tr)
    fmt.save(args.out_dir/'train_feature_scaler.json')
    for name, df in [('train',tr),('validation',val),('test',test)]:
        df.to_csv(args.out_dir/f'{name}_loaded.csv',index=False)
    import torch
    from transformers import (AutoTokenizer,AutoModelForSequenceClassification,
                              BitsAndBytesConfig,TrainingArguments,Trainer,
                              DataCollatorWithPadding)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError('4-bit QLoRA needs a compatible NVIDIA CUDA GPU')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model_id=args.model_id
    try:
        tokenizer=AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except OSError as exc:
        raise RuntimeError('Cannot load Phi-4-mini tokenizer. Verify model access and Transformers compatibility.') from exc
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='left'

    class TraceDataset(torch.utils.data.Dataset):
        def __init__(self,df, labeled=True):
            self.df=df.reset_index(drop=True)
            self.inputs=[]
            for _,r in self.df.iterrows():
                obj=tokenizer(fmt.format(r, task),truncation=False,add_special_tokens=True)
                if len(obj['input_ids']) > args.max_length:
                    raise ValueError('Telemetry exceeds MAX_LENGTH; increase MAX_LENGTH to avoid dropping features.')
                self.inputs.append({**obj,'labels':int(r.target)} if labeled else obj)
        def __len__(self):return len(self.inputs)
        def __getitem__(self,i):return self.inputs[i]

    ds_tr,ds_val=TraceDataset(tr),TraceDataset(val)
    ds_test=TraceDataset(test, labeled=False)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
    base=AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id=label2id, quantization_config=quant, device_map='auto',
        trust_remote_code=True, ignore_mismatched_sizes=True)
    base.config.pad_token_id=tokenizer.pad_token_id
    base.config.problem_type='single_label_classification'
    base.config.use_cache=False
    available = {name.rsplit('.', 1)[-1] for name, _ in base.named_modules()}
    requested = {'qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj', 'score'}
    if requested - available:
        raise RuntimeError(f'Phi-4 modules unavailable: {sorted(requested - available)}')
    base=prepare_model_for_kbit_training(base)
    peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
        target_modules=['qkv_proj','o_proj','gate_up_proj','down_proj'],
        # Keep randomly initialized classification head trainable AND in the adapter.
        modules_to_save=['score'],task_type='SEQ_CLS',bias='none')
    model=get_peft_model(base,peft_config)
    model.print_trainable_parameters()

    def compute_metrics(p):
        logits = np.asarray(p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions)
        pred=logits.argmax(-1)
        y=np.asarray(p.label_ids)
        return {'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
                'accuracy':float(accuracy_score(y,pred))}

    kwargs=dict(output_dir=str(args.out_dir/'trainer'),per_device_train_batch_size=1,
        per_device_eval_batch_size=1,gradient_accumulation_steps=8,
        learning_rate=args.lr,num_train_epochs=args.epochs,
        lr_scheduler_type='cosine',warmup_ratio=.05,logging_steps=10,
        save_strategy='epoch',save_total_limit=2,
        load_best_model_at_end=True,metric_for_best_model='balanced_accuracy',
        greater_is_better=True,report_to='none',seed=args.seed,
        bf16=torch.cuda.is_bf16_supported(),fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,remove_unused_columns=False)
    # Adapt to the installed Transformers API, including builds without warmup_ratio.
    import math
    param_names = inspect.signature(TrainingArguments.__init__).parameters
    kwargs['eval_strategy' if 'eval_strategy' in param_names else 'evaluation_strategy'] = 'epoch'
    if 'warmup_ratio' not in param_names:
        kwargs.pop('warmup_ratio', None)
        if 'warmup_steps' in param_names:
            steps_per_epoch = math.ceil(math.ceil(len(ds_tr) / kwargs['per_device_train_batch_size']) /
                                        kwargs['gradient_accumulation_steps'])
            kwargs['warmup_steps'] = max(0, math.ceil(0.05 * steps_per_epoch * args.epochs))
            print(f'Transformers compatibility: using warmup_steps={kwargs["warmup_steps"]}')
        else:
            print('WARNING: This Transformers version supports neither warmup_ratio nor warmup_steps; warmup disabled.')
    unsupported = sorted(k for k in kwargs if k not in param_names)
    if unsupported:
        print('WARNING: Installed TrainingArguments does not support:', unsupported)
        for key in unsupported:
            kwargs.pop(key)
    eval_key = 'eval_strategy' if 'eval_strategy' in param_names else 'evaluation_strategy'
    if eval_key not in param_names or 'save_strategy' not in param_names:
        raise RuntimeError('Your Transformers TrainingArguments is too old for epoch evaluation/checkpoint selection. Upgrade transformers.')
    if 'load_best_model_at_end' not in param_names:
        raise RuntimeError('Your Transformers version cannot select the best validation checkpoint. Upgrade transformers.')
    print('Transformers TrainingArguments compatibility settings:', sorted(kwargs))
    training_args = TrainingArguments(**kwargs)
    trainer=Trainer(model=model,args=training_args,train_dataset=ds_tr,
                    eval_dataset=ds_val,compute_metrics=compute_metrics,
                    data_collator=DataCollatorWithPadding(tokenizer,padding=True))
    trainer.train()
    adapter_dir=args.out_dir/'phi4_mini_lora_adapter'
    trainer.save_model(str(adapter_dir)); tokenizer.save_pretrained(adapter_dir)
    model.eval()
    model.config.use_cache=False

    def predict_prob(ds):
        out = trainer.predict(ds)
        logits = out.predictions[0] if isinstance(out.predictions,tuple) else out.predictions
        logits = np.asarray(logits,dtype=np.float64)
        logits -= logits.max(axis=1,keepdims=True)
        p = np.exp(logits)
        return p/p.sum(axis=1,keepdims=True)

    from sklearn.metrics import classification_report
    all_metrics = []
    for name, df, ds in [('TRAIN',tr,ds_tr),('VALIDATION',val,ds_val),('ALL',test,ds_test)]:
        prob = predict_prob(ds)
        pred = np.asarray(classes)[prob.argmax(axis=1)]
        y = df[task].astype(str).to_numpy()
        labels = sorted(set(classes) | set(y))
        row = metric_row(y,pred,labels,name)
        row['target'] = task
        row['seed'] = SEED
        all_metrics.append(row)
        if name != 'ALL': continue
        predictions = df[['source_file','device_folder','sample_index',task]].copy()
        predictions = predictions.rename(columns={task:'true_label'})
        predictions['prediction'] = pred
        for i, label in enumerate(classes): predictions[f'prob_{label}'] = prob[:,i]
        predictions.to_csv(args.out_dir/'predictions.csv',index=False)
        pd.DataFrame(confusion_matrix(y,pred,labels=labels),index=labels,columns=labels).to_csv(args.out_dir/'confusion_matrix.csv')
        pd.DataFrame(classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(args.out_dir/'classification_report.csv')
        for dataset, idx in df.groupby('dataset_name').indices.items():
            yy, pp = y[idx], pred[idx]
            r = metric_row(yy,pp,sorted(set(classes)|set(yy)),f'dataset:{dataset}')
            r.update(target=task,seed=SEED)
            all_metrics.append(r)
        for device, idx in df.groupby('device_folder').indices.items():
            yy, pp = y[idx], pred[idx]
            r = metric_row(yy,pp,sorted(set(classes)|set(yy)),str(device))
            r.update(target=task,seed=SEED)
            all_metrics.append(r)
    result = pd.DataFrame(all_metrics)
    result.to_csv(args.out_dir/'metrics.csv',index=False)
    print(result.to_string(index=False))
    (args.out_dir/'run_config.json').write_text(json.dumps({'target':task,'classes':classes,'seed':SEED,'features':FEATURES,'epochs':EPOCHS,'train_dir':str(TRAIN_DIR),'test_dir':str(TEST_DIR)},indent=2))

if __name__ == '__main__':
    main()
