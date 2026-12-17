import csv
import hashlib
import html
import io
import json
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image
from django.conf import settings
from django.db import transaction
from django.db.models import Q, Case, When, Value, IntegerField
from django.utils import timezone
from rest_framework.exceptions import ValidationError
from .models import Dataset, Frame, Checkpoint, Experiment, Run, Job

METHODS = {'direct', 'reconstruction', 'adaptive', 'full'}

def install_bundled_checkpoint():
    directory=settings.BASE_DIR/'bundled-models'
    metadata_path=directory/'metadata.json'
    if not metadata_path.exists():return None
    model_path=directory/json.loads(metadata_path.read_text(encoding='utf-8')).get('file','wse2-pilot.pt')
    if not model_path.exists():return None
    existing=Checkpoint.objects.filter(path=str(model_path.resolve())).first()
    if existing:return existing
    metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
    digest=sha256(model_path)
    if digest!=metadata['sha256']:raise ValidationError('Bundled checkpoint checksum mismatch.')
    checkpoint,_=Checkpoint.objects.get_or_create(path=str(model_path.resolve()),defaults={
        'name':metadata['name'],'sha256':digest,'owner':None,
        'metrics':metadata['metrics'],'config':metadata['config']})
    # Earlier bundled models stay available for old experiments, but are no longer the default.
    for older in Checkpoint.objects.filter(owner=None,config__recommended=True).exclude(pk=checkpoint.pk):
        older.config={**older.config,'recommended':False};older.save(update_fields=['config'])
    return checkpoint

def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def visible_checkpoints(user):
    return Checkpoint.objects.filter(Q(owner=user) | Q(owner__isnull=True)).annotate(
        _recommended=Case(When(config__recommended=True,then=Value(1)),default=Value(0),output_field=IntegerField())
    ).order_by('-_recommended','-created_at')

def parse_annotations(path):
    if not path:
        return []
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            values = [float(x) for x in line.split()]
        except ValueError as exc:
            raise ValidationError('Annotations must be YOLO text: class x_center y_center width height.') from exc
        if len(values) != 5 or not all(np.isfinite(values)) or values[0] != 0:
            raise ValidationError('Each annotation needs five finite values and binary class 0.')
        _, x, y, w, h = values
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValidationError('YOLO coordinates must be normalized to 0–1.')
        if x-w/2 < -1e-5 or x+w/2 > 1.00001 or y-h/2 < -1e-5 or y+h/2 > 1.00001:
            raise ValidationError('An annotation extends outside the image.')
        rows.append(values)
    return rows

def import_sample(user):
    install_bundled_checkpoint()
    existing = Dataset.objects.filter(owner=user, is_sample=True).first()
    if existing:
        return existing
    source = settings.SAMPLE_DATA_ROOT
    if not (source / 'image').is_dir():
        raise ValidationError('The WSe2 sample dataset is not installed. See README for the dataset download command.')
    split = json.loads(settings.SPLIT_PATH.read_text(encoding='utf-8'))
    lookup = {str(i): group for group in ('train', 'validation', 'test') for i in split[f'{group}_ids']}
    prepared = []
    for path in sorted((source/'image').glob('*.png'), key=lambda p: int(p.stem)):
        with Image.open(path) as image:
            width, height = image.size
        annotation = source/'bbox'/f'{path.stem}.txt'
        prepared.append(dict(name=f'WSe2 frame {path.stem}', image_path=str(path.resolve()),
            annotation_path=str(annotation.resolve()) if annotation.exists() else '',
            sha256=sha256(path), width=width, height=height,
            annotation_count=len(parse_annotations(annotation)) if annotation.exists() else 0,
            split=lookup.get(path.stem, 'unassigned')))
    if len(prepared) != 107:
        raise ValidationError(f'Expected 107 audited frames; found {len(prepared)}. Import aborted.')
    with transaction.atomic():
        dataset = Dataset.objects.create(owner=user, name='WSe₂ atomic defects',
            source='EMSeek · experimental STEM · annotation-relative benchmark',
            revision=split['dataset_revision'], is_sample=True)
        Frame.objects.bulk_create([Frame(dataset=dataset, **fields) for fields in prepared])
    return dataset

def upload_dataset(user, name, files, annotation_files=()):
    if not files or len(files) > 30:
        raise ValidationError('Upload between 1 and 30 PNG or TIFF images.')
    directory = settings.VAR_DIR/'uploads'/uuid.uuid4().hex
    directory.mkdir(parents=True)
    annotation_map = {}
    for uploaded in annotation_files:
        if uploaded.size > 2_000_000 or Path(uploaded.name).suffix.lower() != '.txt':
            raise ValidationError('Annotations must be YOLO .txt files under 2 MB each.')
        target = directory/(uuid.uuid4().hex+'.txt')
        target.write_bytes(uploaded.read())
        parse_annotations(target)
        annotation_map[Path(uploaded.name).stem] = target
    records = []
    for uploaded in files:
        if uploaded.size > 32_000_000 or Path(uploaded.name).suffix.lower() not in {'.png','.tif','.tiff'}:
            raise ValidationError('Supported uploads are PNG/TIFF images under 32 MB each.')
        try:
            with Image.open(uploaded) as image:
                if image.width*image.height > 16_777_216 or min(image.size) < 32:
                    raise ValidationError('Image dimensions must be at least 32 pixels and at most 16 megapixels.')
                if image.mode not in {'L','RGB','RGBA','P'}:
                    raise ValidationError('This release supports 8-bit images. Preserve native higher-bit-depth data for a separately calibrated workflow.')
                image = image.convert('L')
                target = directory/(uuid.uuid4().hex+'.png')
                image.save(target)
                width,height = image.size
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValidationError('An uploaded image could not be decoded.') from exc
        annotation = annotation_map.get(Path(uploaded.name).stem)
        records.append(dict(name=Path(uploaded.name).name, image_path=str(target),
            annotation_path=str(annotation) if annotation else '', sha256=sha256(target),
            width=width,height=height,annotation_count=len(parse_annotations(annotation)) if annotation else 0))
    with transaction.atomic():
        dataset = Dataset.objects.create(owner=user,name=(name or 'Uploaded microscopy')[:180])
        Frame.objects.bulk_create([Frame(dataset=dataset,**row) for row in records])
    return dataset

def frame_json(frame):
    return {'id':frame.pk,'name':frame.name,'width':frame.width,'height':frame.height,
        'has_annotations':bool(frame.annotation_path),'annotation_count':frame.annotation_count,
        'split':frame.split,'preview_url':f'/api/frames/{frame.pk}/preview/',
        'reference_locked':frame.split in {'test','confirmation'},'sha256':frame.sha256}

def dataset_json(dataset, detail=False):
    frames = list(dataset.images.all())
    out = {'id':dataset.pk,'name':dataset.name,'source':dataset.source,'revision':dataset.revision,
        'is_sample':dataset.is_sample,'image_count':len(frames),
        'annotation_count':sum(f.annotation_count for f in frames),'created_at':dataset.created_at.isoformat()}
    out['preview_url']=f'/api/frames/{frames[0].pk}/preview/' if frames else None
    if detail:
        out['images']=[frame_json(f) for f in frames]
    return out

def checkpoint_json(checkpoint):
    return {'id':checkpoint.pk,'name':checkpoint.name,'sha256':checkpoint.sha256,
        'metrics':checkpoint.metrics,'config':checkpoint.config,'created_at':checkpoint.created_at.isoformat()}

def job_json(job):
    return {'id':job.pk,'kind':job.kind,'status':job.status,'progress':job.progress,
        'message':job.message,'error':job.error,'result':job.result,'experiment_id':job.experiment_id,
        'cancel_requested':job.cancel_requested,'created_at':job.created_at.isoformat()}

def run_json(run):
    result = run.result.copy()
    complete = run.experiment.status == 'succeeded'
    artifacts = {}
    for key in (result.get('artifacts') or {}):
        if not complete and any(s in key.lower() for s in ('reference','truth','label','report','metric','evaluation')):
            continue
        artifacts[key if key.endswith('_url') else key+'_url'] = f'/api/runs/{run.pk}/artifacts/{key}/'
    if complete:
        artifacts['reference_url'] = f'/api/experiments/{run.experiment_id}/reference/'
    return {'id':run.pk,'method':run.method,'fraction':run.fraction,'status':run.status,
        'seed':run.seed,'detections':result.get('detections',[]),'count':result.get('count',0),
        'metrics':result.get('metrics') if complete else None,'artifacts':artifacts,
        'model_name':result.get('model_name','Pending'), 'observed_fraction':result.get('observed_fraction',run.fraction),
        'measured_pixels':result.get('measured_pixels',0),'total_pixels':result.get('total_pixels',0),
        'latency_ms':result.get('latency_ms',0)}

def experiment_json(experiment):
    job = experiment.jobs.order_by('-created_at').first()
    return {'id':experiment.pk,'name':experiment.name,'dataset_id':experiment.dataset_id,
        'image_id':experiment.frame_id,'frame':frame_json(experiment.frame),
        'dataset_name':experiment.dataset.name,'status':experiment.status,'mode':experiment.mode,
        'config':experiment.config,'error':experiment.error,
        'checkpoint_id':experiment.checkpoint_id,'created_at':experiment.created_at.isoformat(),
        'job_id':job.pk if job else None,'job':job_json(job) if job else None,
        'runs':[run_json(r) for r in experiment.runs.select_related('experiment').order_by('fraction','method')],
        'report_url':f'/api/experiments/{experiment.pk}/report/' if experiment.status=='succeeded' else None,
        'download_url':f'/api/experiments/{experiment.pk}/export/' if experiment.status=='succeeded' else None,
        'export_url':f'/api/experiments/{experiment.pk}/export/' if experiment.status=='succeeded' else None,
        'evaluation_scope':experiment.frame.split if experiment.frame.annotation_path else 'unlabelled',
        'limitations':['Retrospective sampling is not measured physical dose saving.',
            'Accuracy is relative to supplied annotations; source acquisition groups are unresolved.']}

def experiment_summary(experiment):
    return {'id':experiment.pk,'name':experiment.name,'dataset_id':experiment.dataset_id,
        'dataset_name':experiment.dataset.name,'image_id':experiment.frame_id,'image_name':experiment.frame.name,
        'status':experiment.status,'mode':experiment.mode,'config':experiment.config,
        'created_at':experiment.created_at.isoformat(),'checkpoint_id':experiment.checkpoint_id}

def enqueue(job):
    if settings.JOB_MODE == 'celery':
        from .tasks import execute_job
        transaction.on_commit(lambda: execute_job.delay(job.pk))
    return job

def create_experiment(user, payload):
    if not isinstance(payload,Mapping):raise ValidationError('Experiment input must be a JSON object.')
    try:
        dataset = Dataset.objects.get(pk=int(payload['dataset_id']),owner=user)
        image_id = payload.get('image_id') or payload.get('frame_id')
        frame = dataset.images.get(pk=int(image_id)) if image_id else dataset.images.exclude(split='test').first()
        if frame is None:
            raise ValidationError('Select an image to analyse.')
        fractions = payload.get('fractions') or [payload.get('fraction',.2)]
        fractions = sorted(set(float(f) for f in fractions))
        methods = list(dict.fromkeys(payload.get('methods') or [payload.get('method','direct')]))
        seed = int(payload.get('seed',125))
    except (KeyError,ValueError,TypeError,Dataset.DoesNotExist,Frame.DoesNotExist) as exc:
        raise ValidationError('Select a valid dataset, image, methods and numeric sampling fractions.') from exc
    if not 1 <= len(fractions) <= 6 or any(not np.isfinite(f) or f<.01 or f>1 for f in fractions):
        raise ValidationError('Choose up to six sampling fractions between 0.01 and 1.')
    if not methods or not set(methods)<=METHODS or not 0<=seed<=2**31-1:
        raise ValidationError('Invalid method or seed.')
    if frame.split in {'test','confirmation'} and not payload.get('final_test',False):
        raise ValidationError('Final-test images are locked by default. Use a validation image, or explicitly mark a frozen final-test run.')
    if frame.split in {'test','confirmation'} and Experiment.objects.filter(frame=frame,reference_revealed=True).exists():
        raise ValidationError('This test reference has been revealed. Use a new untouched test field for further final evaluation.')
    if frame.split in {'test','confirmation'} and Experiment.objects.filter(frame=frame,status__in=['queued','running']).exists():
        raise ValidationError('A locked evaluation for this field is already active. Wait for it to finish.')
    if 'adaptive' in methods and not payload.get('checkpoint_id'):
        raise ValidationError('Adaptive sampling needs a trained detector.')
    if 'adaptive' in methods and not any(.2<f<1 for f in fractions):
        raise ValidationError('Adaptive sampling starts from a 20% preview. Include a budget above 20%.')
    checkpoint = None
    if payload.get('checkpoint_id'):
        try:
            checkpoint = visible_checkpoints(user).get(pk=int(payload['checkpoint_id']))
        except (ValueError,Checkpoint.DoesNotExist):
            raise ValidationError('The selected checkpoint is unavailable.')
    mode = 'benchmark' if frame.annotation_path and payload.get('mode','benchmark')=='benchmark' else 'analysis'
    config = {'fractions':fractions,'methods':methods,'seed':seed,
        'checkpoint_id':checkpoint.pk if checkpoint else None,'frame_sha256':frame.sha256,
        'dataset_revision':dataset.revision,'split':frame.split,
        'sampling':'exact-count seeded nested random pixels','matching_tolerance_pixels':4}
    with transaction.atomic():
        experiment = Experiment.objects.create(owner=user,dataset=dataset,frame=frame,checkpoint=checkpoint,
            name=str(payload.get('name') or f'{frame.name} · sampling comparison')[:200],mode=mode,config=config)
        combinations = {(m,1.0 if m=='full' else f) for m in methods for f in fractions if m!='adaptive' or .2<f<1}
        Run.objects.bulk_create([Run(experiment=experiment,method=m,fraction=f,seed=seed)
            for m,f in sorted(combinations,key=lambda v:(v[1],v[0]))])
        enqueue(Job.objects.create(owner=user,experiment=experiment,kind='analysis'))
    return experiment

def create_training(user,payload):
    if not isinstance(payload,Mapping):raise ValidationError('Training input must be a JSON object.')
    # The audited corpus has a known split. Customer retraining needs its own reviewed split.
    if payload.get('dataset_id'):
        try:dataset=Dataset.objects.get(pk=int(payload['dataset_id']),owner=user)
        except (ValueError,TypeError,Dataset.DoesNotExist):raise ValidationError('Select your audited WSe2 sample dataset.')
        if not dataset.is_sample:raise ValidationError('This training recipe uses the audited WSe2 corpus and frozen split. Uploaded datasets need a reviewed training split first.')
    def number(key,default,low,high):
        try:value=int(payload.get(key,default))
        except (ValueError,TypeError):raise ValidationError(f'{key} must be an integer.')
        if not low<=value<=high:raise ValidationError(f'{key} must be between {low} and {high}.')
        return value
    config={'epochs':number('epochs',10,1,100),'steps_per_epoch':number('steps_per_epoch',100,1,500),
        'batch_size':number('batch_size',4,1,16),'patch_size':number('patch_size',128,64,256),
        'seed':number('seed',1252026,0,2**31-1)}
    try:learning_rate=float(payload.get('learning_rate',.001))
    except (ValueError,TypeError):raise ValidationError('Learning rate must be numeric.')
    if not np.isfinite(learning_rate) or not 0.000001<=learning_rate<=.1:raise ValidationError('Learning rate must be between 0.000001 and 0.1.')
    config['learning_rate']=learning_rate
    config['name']=str(payload.get('name') or 'WSe2 U-Net training')[:150]
    if config['patch_size']%16:raise ValidationError('Patch size must be divisible by 16.')
    if not (settings.SAMPLE_DATA_ROOT/'image').exists():raise ValidationError('Install the audited WSe2 dataset first.')
    return enqueue(Job.objects.create(owner=user,kind='training',payload=config,message='Queued for CPU/GPU training'))

def report_html(experiment):
    data=experiment_json(experiment)
    rows=[]
    for r in data['runs']:
        m=r['metrics'] or {}
        rows.append('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in [r['method'],f"{r['observed_fraction']:.1%}",r['count'],
            m.get('precision','Unavailable'),m.get('recall','Unavailable'),m.get('f1','Unavailable'),round(r['latency_ms'],1),r['model_name']])+'</tr>')
    return '<!doctype html><html><head><meta charset="utf-8"><title>AuditSTEM experiment report</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#172a34}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;background:#f1f5f4;padding:20px}h1{color:#096b66}@media print{body{margin:0}}</style></head><body>'+f'<h1>{html.escape(experiment.name)}</h1><p>AuditSTEM · {html.escape(experiment.created_at.isoformat())}</p><p>Dataset: {html.escape(experiment.dataset.name)}. Evaluation scope: {html.escape(data["evaluation_scope"])}.</p>'+ '<table><thead><tr><th>Method</th><th>Observed</th><th>Candidates</th><th>Precision</th><th>Recall</th><th>F1</th><th>Latency ms</th><th>Model</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table><h2>Scientific scope</h2><p>Metrics compare predictions with supplied annotations. Unlabelled images have no measured precision or recall. Retrospective pixel masking does not establish physical dose, scan-time or damage reduction. A classical baseline is not a trained neural model. This interpolation comparison does not establish superiority over FSHNet or other modern reconstruction methods.</p><h2>Frozen configuration</h2><pre>'+html.escape(json.dumps(experiment.config,indent=2))+'</pre><h2>Provenance</h2><p>Frame SHA256: '+html.escape(experiment.frame.sha256)+'</p><p>Coordinates: zero-based original-image pixels. Matching tolerance: 4 pixels, one-to-one. Source grouping remains unresolved.</p></body></html>'

def export_bundle(experiment):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('experiment.json',json.dumps(experiment_json(experiment),indent=2,ensure_ascii=False))
        archive.writestr('report.html',report_html(experiment))
        for run in experiment.runs.all():
            table=io.StringIO();writer=csv.writer(table);writer.writerow(['x','y','score'])
            for d in run.result.get('detections',[]):writer.writerow([d['x'],d['y'],d['score']])
            archive.writestr(f'run-{run.pk}/detections.csv',table.getvalue())
            archive.writestr(f'run-{run.pk}/result.json',json.dumps(run.result,indent=2))
            for key,path in run.result.get('artifacts',{}).items():
                path=Path(path).resolve()
                if path.is_file() and path.is_relative_to(settings.VAR_DIR.resolve()):
                    archive.write(path,f'run-{run.pk}/artifacts/{path.name}')
    return buffer.getvalue()
