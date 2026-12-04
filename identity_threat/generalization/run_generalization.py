"""Step 10 orchestration: generate NEW dev cohorts, train, audit, save.

Run: python -m identity_threat.generalization.run_generalization \
       --config configs/generalization.yaml

Does not access data/raw, data/stress, frozen test, or previous model files.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from identity_threat.features.build_features import build_features
from identity_threat.generalization.config import load_generalization_config
from identity_threat.generalization.generate import (generate_cohort,validate_cohorts,save_cohort)
from identity_threat.generalization.modeling import (load_allowlist,prepare_cohort,
                                    train_candidates,sha256_file)
from identity_threat.generalization.report import (diagnostic_details,create_pr_chart,
                                     write_summary)


def execute(config_path: str | Path) -> dict:
    cfg=load_generalization_config(config_path)
    feature_names=load_allowlist(cfg.feature_manifest)
    tr_e,tr_l=generate_cohort(cfg.train,'GENTr',shift=False)
    va_e,va_l=generate_cohort(cfg.validation,'GENVa',shift=True)
    validate_cohorts(tr_e,tr_l,va_e,va_l)
    # Labels are not passed into build_features. New users prevent cross-cohort histories.
    tr_f=build_features(tr_e)
    va_f=build_features(va_e)
    tr=prepare_cohort(tr_e,tr_l,tr_f,feature_names)
    va=prepare_cohort(va_e,va_l,va_f,feature_names)
    # Don't write outputs until all integrity checks passed.
    save_cohort(tr_e,tr_l,cfg.output_data_dir/'train')
    save_cohort(va_e,va_l,cfg.output_data_dir/'validation')
    tr_f.to_csv(cfg.output_data_dir/'train'/'identity_features.csv',index=False)
    va_f.to_csv(cfg.output_data_dir/'validation'/'identity_features.csv',index=False)
    results=train_candidates(tr,va,feature_names,cfg.max_validation_fpr,cfg.train.seed)
    output=cfg.output_report_dir
    (output/'models').mkdir(parents=True,exist_ok=True)
    (output/'figures').mkdir(parents=True,exist_ok=True)
    metadata={'feature_schema':'v1','feature_columns':feature_names,'max_development_fpr':cfg.max_validation_fpr,
              'validation_threshold_selection':True,'original_test_used':False,
              'april_stress_used':False,'uncalibrated_scores':True,'models':{}}
    report={'source':'NEW synthetic development simulator', 'train_events':len(tr),
            'validation_events':len(va),'train_users':int(tr.user_id.nunique()),
            'validation_users':int(va.user_id.nunique()),
            'train_malicious':int(tr.is_malicious.sum()),
            'validation_malicious':int(va.is_malicious.sum()),
            'train_seed':cfg.train.seed,'validation_seed':cfg.validation.seed,
            'config_sha256':sha256_file(Path(config_path)),
            'feature_manifest_sha256':sha256_file(cfg.feature_manifest),
            'models':{}}
    predict=va[['event_id','timestamp','user_id']].copy()
    for name,item in results.items():
        scores = item['scores']
        threshold = float(item['threshold'])
        d,frame=diagnostic_details(va,scores,threshold)
        report['models'][name]={'metrics':item['metrics'],'diagnostics':d,
                                'threshold':threshold}
        predict[f'{name}_score']=scores
        predict[f'{name}_alert']=(scores>=threshold).astype(int)
        if item['model'] is not None:
            filename=f'{name}.joblib'
            path=output/'models'/filename
            joblib.dump(item['model'],path)
            metadata['models'][name]={'artifact':str(path),'sha256':sha256_file(path),
                                      'threshold':threshold,'fit_data':'new development train only'}
        else:
            metadata['models'][name]={'artifact':None,'threshold':1.0,'fixed_rule':True}
    # Offline labels, never available as model-input features.
    predict=predict.merge(va_l,on='event_id',validate='one_to_one')
    predict.to_csv(output/'development_predictions.csv',index=False)
    (output/'development_metrics.json').write_text(json.dumps(report,indent=2,default=str)+'\n',encoding='utf-8')
    (output/'models'/'model_registry_step10.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    create_pr_chart(va,results,output/'figures'/'development_precision_recall.png')
    write_summary(output/'development_summary.md',report)
    return report


def main():
    parser=argparse.ArgumentParser(description='Step 10: synthetic generalization development')
    parser.add_argument('--config',default='configs/generalization.yaml')
    args=parser.parse_args()
    report=execute(args.config)
    print(f"New development TRAIN: {report['train_events']:,} events; "
          f"new VALIDATION: {report['validation_events']:,} events")
    print('New synthetic-development results (NOT unbiased final test):')
    for name,info in report['models'].items():
        m = info['metrics']
        d = info['diagnostics']
        print(f"  {name:16} precision={m['precision']:.3f} recall={m['recall']:.3f} "
              f"FPR={m['fpr']:.3f} AP={m['average_precision']:.3f} "
              f"FP/day={d['false_alerts_per_active_day']:.2f}")
    print('Report: artifacts/generalization/development_summary.md')
    print('Original January test and April stress not opened; NO deployment claims.')


if __name__=='__main__':
    main()
