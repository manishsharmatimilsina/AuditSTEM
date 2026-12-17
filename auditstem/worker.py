import json
import traceback
from pathlib import Path
from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone
from .models import Job, Run, Checkpoint, Experiment
from .services import sha256

class JobCancelled(Exception):pass

def process_job(job_id):
    close_old_connections()
    if Job.objects.filter(pk=job_id,status='queued').update(status='running',message='Starting scientific worker') != 1:
        return {'status':'not_claimed'}
    job=Job.objects.get(pk=job_id)
    try:
        if job.cancel_requested:raise JobCancelled()
        if job.kind=='analysis':
            result=process_analysis(job)
        elif job.kind=='training':
            result=process_training(job)
        else:raise ValueError('Unknown job kind')
        Job.objects.filter(pk=job.pk).update(status='succeeded',progress=100,message='Completed',result=result,updated_at=timezone.now())
        return result
    except JobCancelled:
        Job.objects.filter(pk=job.pk).update(status='cancelled',message='Cancelled by researcher',updated_at=timezone.now())
        if job.experiment_id:
            Experiment.objects.filter(pk=job.experiment_id).update(status='cancelled')
            Run.objects.filter(experiment_id=job.experiment_id,status__in=['queued','running']).update(status='cancelled')
        return {'status':'cancelled'}
    except Exception as exc:
        error=str(exc)[:1500]
        Job.objects.filter(pk=job.pk).update(status='failed',message='Scientific job failed',error=error,updated_at=timezone.now())
        if job.experiment_id:
            Experiment.objects.filter(pk=job.experiment_id).update(status='failed',error=error)
            Run.objects.filter(experiment_id=job.experiment_id,status__in=['queued','running']).update(status='failed')
        (settings.VAR_DIR/'errors').mkdir(exist_ok=True)
        (settings.VAR_DIR/'errors'/f'job-{job.pk}.txt').write_text(traceback.format_exc(),encoding='utf-8')
        return {'status':'failed','error':error}
    finally:close_old_connections()

def process_analysis(job):
    from auditstem.science import run_analysis
    experiment=job.experiment
    experiment.status='running';experiment.save(update_fields=['status'])
    initialization_ms=0.0
    if experiment.checkpoint:
        import time
        import numpy as np
        from auditstem.science.learning import predict_scores
        started=time.perf_counter()
        Job.objects.filter(pk=job.pk).update(message='Initializing trained detector on synthetic input')
        shape=(experiment.frame.height,experiment.frame.width)
        predict_scores(np.zeros(shape,dtype=np.float32),np.ones(shape,dtype=np.float32),experiment.checkpoint.path)
        initialization_ms=(time.perf_counter()-started)*1000
    runs=list(experiment.runs.order_by('fraction','method'))
    for index,run in enumerate(runs):
        if Job.objects.get(pk=job.pk).cancel_requested:raise JobCancelled()
        run.status='running';run.save(update_fields=['status'])
        Job.objects.filter(pk=job.pk).update(progress=100*index/len(runs),message=f'{run.method} at {run.fraction:.0%} observations',updated_at=timezone.now())
        output=settings.VAR_DIR/'runs'/str(run.pk);output.mkdir(parents=True,exist_ok=True)
        result=run_analysis(experiment.frame.image_path,output,run.fraction,run.method,run.seed,
            checkpoint_path=experiment.checkpoint.path if experiment.checkpoint else None,
            annotations_path=experiment.frame.annotation_path if experiment.mode=='benchmark' else None)
        result['provenance']={'frame_sha256':experiment.frame.sha256,'checkpoint_sha256':experiment.checkpoint.sha256 if experiment.checkpoint else None,
            'dataset_revision':experiment.dataset.revision,'split':experiment.frame.split,'mode':experiment.mode,
            'timing_mode':'model prewarmed on synthetic input; initialization reported separately',
            'model_initialization_ms':initialization_ms}
        run.result=result;run.status='succeeded';run.save(update_fields=['result','status'])
    # Evaluation-only overlays are produced after every measurement condition is finished.
    # They never enter detector inputs, acquisition decisions or in-progress previews.
    if experiment.mode=='benchmark' and experiment.frame.annotation_path:
        from PIL import Image, ImageDraw
        from auditstem.science import load_annotations
        with Image.open(experiment.frame.image_path) as source:
            reference=source.convert('RGB')
        targets=load_annotations(experiment.frame.annotation_path,(reference.height,reference.width))
        for run in experiment.runs.all():
            result=run.result;metrics=result.get('metrics')
            if metrics is None:continue
            image=reference.copy();draw=ImageDraw.Draw(image)
            matched_predictions=set(metrics.get('matched_prediction_indices',[]))
            matched_targets=set(metrics.get('matched_annotation_indices',[]))
            for index,detection in enumerate(result.get('detections',[])):
                x,y=detection['x'],detection['y']
                color='#20d39c' if index in matched_predictions else '#ff725f'
                draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
            for index,(x,y) in enumerate(targets):
                if index not in matched_targets:
                    draw.rectangle((x-5,y-5,x+5,y+5),outline='#62c7ff',width=2)
            path=settings.VAR_DIR/'runs'/str(run.pk)/'evaluation.png'
            image.save(path)
            result['artifacts']['evaluation']=str(path.resolve())
            result['evaluation_legend']={'matched_prediction':'green','false_positive':'red','missed_annotation':'blue',
                'scope':'Evaluation only; all comparison runs completed before this artifact was made.'}
            run.result=result;run.save(update_fields=['result'])
    experiment.status='succeeded';experiment.finished_at=timezone.now();experiment.save(update_fields=['status','finished_at'])
    return {'experiment_id':experiment.pk,'run_count':len(runs),'model_initialization_ms':initialization_ms}

def process_training(job):
    from auditstem.science import train_model
    output=settings.VAR_DIR/'checkpoints'/f'job-{job.pk}';output.mkdir(parents=True,exist_ok=True)
    def progress(*args,**kwargs):
        if Job.objects.get(pk=job.pk).cancel_requested:raise JobCancelled()
        update=kwargs or (args[0] if args and isinstance(args[0],dict) else {})
        value=update.get('progress',update.get('percent',0))
        if 'progress' in update:value=float(value)*100
        message=update.get('message') or json.dumps(update,default=str)[:300]
        Job.objects.filter(pk=job.pk).update(progress=float(value),message=str(message)[:500],updated_at=timezone.now())
    parameters=job.payload.copy()
    checkpoint_name=parameters.pop('name',f'WSe2 U-Net · training {job.pk}')
    result=train_model(settings.SAMPLE_DATA_ROOT,settings.SPLIT_PATH,output,progress_callback=progress,**parameters)
    checkpoint_path=result.get('checkpoint_path') or result.get('checkpoint') or result.get('path')
    if not checkpoint_path or not Path(checkpoint_path).exists():raise ValueError('Training did not produce a checkpoint artifact.')
    records=result.get('validation_metrics') or []
    metrics=result.get('metrics') or {}
    if isinstance(records,list) and records:
        metrics={key:sum(r['metrics'].get(key,0) for r in records)/len(records) for key in ['precision','recall','f1']}
        metrics.update(scope='Mean across validation image/budget records; not final-test performance',record_count=len(records))
    checkpoint=Checkpoint.objects.create(owner=job.owner,name=checkpoint_name,path=str(checkpoint_path),
        sha256=sha256(checkpoint_path),metrics=metrics,
        config={'training':job.payload,'dataset_revision':'8f4a987c78af743098459e5d467f2c1b5f5c11b3',**result.get('config',{}),'metadata':result.get('metadata',{})})
    return {'checkpoint_id':checkpoint.pk,**result}
