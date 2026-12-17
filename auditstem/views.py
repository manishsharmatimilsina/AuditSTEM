import io
import mimetypes
import os
from collections.abc import Mapping
from pathlib import Path
from PIL import Image, ImageDraw
from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.http import FileResponse, HttpResponse, HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from rest_framework.decorators import api_view
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response
from .models import Dataset, Frame, Experiment, Run, Job, Checkpoint, Review, ChatMessage
from . import services

# Runtime credentials are deliberately kept out of database rows, exports and logs.
RUNTIME_SETTINGS = {}

def register(request):
    if request.user.is_authenticated:return redirect('dashboard')
    form=UserCreationForm(request.POST or None)
    if request.method=='POST' and form.is_valid():
        user=form.save();login(request,user);return redirect('dashboard')
    return render(request,'registration/register.html',{'form':form})

@login_required
def dashboard(request):return render(request,'auditstem/dashboard.html')
@login_required
def datasets(request):return render(request,'auditstem/datasets.html')
@login_required
def dataset_detail(request,pk):
    get_object_or_404(Dataset,pk=pk,owner=request.user)
    return render(request,'auditstem/dataset_detail.html',{'dataset_id':pk})
@login_required
def experiment_detail(request,pk):
    get_object_or_404(Experiment,pk=pk,owner=request.user)
    return render(request,'auditstem/experiment_detail.html',{'experiment_id':pk})
@login_required
def training(request):return render(request,'auditstem/training.html')
@login_required
def copilot(request):return render(request,'auditstem/copilot.html')

@api_view(['GET'])
def api_dashboard(request):
    datasets=list(Dataset.objects.filter(owner=request.user).order_by('-created_at'))
    experiments=list(Experiment.objects.filter(owner=request.user).select_related('dataset','frame','checkpoint').order_by('-created_at')[:12])
    jobs=list(Job.objects.filter(owner=request.user).order_by('-created_at')[:12])
    checkpoints=list(services.visible_checkpoints(request.user))
    return Response({'datasets':[services.dataset_json(d) for d in datasets],
        'experiments':[services.experiment_summary(e) for e in experiments],
        'jobs':[services.job_json(j) for j in jobs],
        'checkpoints':[services.checkpoint_json(c) for c in checkpoints],
        'stats':{'datasets':len(datasets),'images':sum(d.images.count() for d in datasets),
            'experiments':Experiment.objects.filter(owner=request.user).count(),
            'completed_experiments':Experiment.objects.filter(owner=request.user,status='succeeded').count(),
            'checkpoints':len(checkpoints),'active_jobs':Job.objects.filter(owner=request.user,status__in=['queued','running']).count()},
        'worker_mode':settings.JOB_MODE})

@api_view(['GET','POST'])
def api_datasets(request):
    if request.method=='GET':return Response([services.dataset_json(d) for d in Dataset.objects.filter(owner=request.user).order_by('-created_at')])
    files=request.FILES.getlist('images') or request.FILES.getlist('files')
    annotations=request.FILES.getlist('annotations') or request.FILES.getlist('labels')
    dataset=services.upload_dataset(request.user,str(request.data.get('name','')),files,annotations)
    return Response(services.dataset_json(dataset,True),status=201)

@api_view(['POST'])
def api_import_sample(request):
    return Response(services.dataset_json(services.import_sample(request.user),True),status=201)

@api_view(['GET'])
def api_dataset(request,pk):
    return Response(services.dataset_json(get_object_or_404(Dataset,pk=pk,owner=request.user),True))

@login_required
def frame_preview(request,pk):
    frame=get_object_or_404(Frame,pk=pk,dataset__owner=request.user)
    if frame.split in {'test','confirmation'}:
        image=Image.new('RGB',(400,300),'#e7efed');draw=ImageDraw.Draw(image)
        draw.text((50,140),'Final-test reference locked',fill='#264d47')
    else:
        with Image.open(frame.image_path) as source:
            image=source.convert('RGB');image.thumbnail((320,320))
    output=io.BytesIO();image.save(output,format='PNG');output.seek(0)
    return FileResponse(output,content_type='image/png')

@api_view(['GET','POST'])
def api_experiments(request):
    if request.method=='GET':
        return Response([services.experiment_summary(e) for e in Experiment.objects.filter(owner=request.user).select_related('dataset','frame').order_by('-created_at')[:100]])
    return Response(services.experiment_json(services.create_experiment(request.user,request.data)),status=201)

@api_view(['GET'])
def api_experiment(request,pk):
    return Response(services.experiment_json(get_object_or_404(Experiment,pk=pk,owner=request.user)))

@api_view(['GET'])
def api_jobs(request):
    return Response([services.job_json(j) for j in Job.objects.filter(owner=request.user).order_by('-created_at')[:50]])

@api_view(['GET'])
def api_job(request,pk):
    return Response(services.job_json(get_object_or_404(Job,pk=pk,owner=request.user)))

@api_view(['POST'])
def api_cancel(request,pk):
    job=get_object_or_404(Job,pk=pk,owner=request.user)
    if job.status not in {'queued','running'}:raise ValidationError('Only queued/running jobs can be cancelled.')
    job.cancel_requested=True;job.save(update_fields=['cancel_requested'])
    return Response(services.job_json(job))

@api_view(['GET','POST'])
def api_training(request):
    if request.method=='GET':return Response([services.job_json(j) for j in Job.objects.filter(owner=request.user,kind='training').order_by('-created_at')])
    return Response(services.job_json(services.create_training(request.user,request.data)),status=201)

@api_view(['GET'])
def api_checkpoints(request):
    return Response([services.checkpoint_json(c) for c in services.visible_checkpoints(request.user)])

@login_required
def artifact(request,pk,key):
    run=get_object_or_404(Run,pk=pk,experiment__owner=request.user)
    if run.experiment.status!='succeeded' and key not in {'observed','overlay','mask','scores'}:
        return HttpResponseForbidden('Evaluation artifacts are locked until the comparison finishes.')
    path=(run.result.get('artifacts') or {}).get(key)
    if not path:return HttpResponse(status=404)
    resolved=Path(path).resolve()
    if not resolved.is_relative_to(settings.VAR_DIR.resolve()) or not resolved.is_file():return HttpResponse(status=404)
    return FileResponse(open(resolved,'rb'),content_type=mimetypes.guess_type(resolved.name)[0] or 'application/octet-stream')

@login_required
def reference(request,pk):
    experiment=get_object_or_404(Experiment,pk=pk,owner=request.user)
    if experiment.status!='succeeded':return HttpResponseForbidden('Reference images remain locked until all comparison runs finish.')
    if experiment.frame.split in {'test','confirmation'} and Experiment.objects.filter(frame=experiment.frame,status__in=['queued','running']).exclude(pk=experiment.pk).exists():
        return HttpResponseForbidden('Other locked comparisons for this field are still running.')
    if not experiment.reference_revealed:
        experiment.reference_revealed=True;experiment.save(update_fields=['reference_revealed'])
    return FileResponse(open(experiment.frame.image_path,'rb'),content_type='image/png')

@login_required
def report(request,pk):
    experiment=get_object_or_404(Experiment,pk=pk,owner=request.user)
    if experiment.status!='succeeded':return HttpResponseForbidden('Report is available after the comparison finishes.')
    return HttpResponse(services.report_html(experiment),content_type='text/html; charset=utf-8')

@login_required
def export(request,pk):
    experiment=get_object_or_404(Experiment,pk=pk,owner=request.user)
    if experiment.status!='succeeded':return HttpResponseForbidden('Exports are available after the comparison finishes.')
    response=HttpResponse(services.export_bundle(experiment),content_type='application/zip')
    response['Content-Disposition']=f'attachment; filename="auditstem-experiment-{pk}.zip"'
    return response

@api_view(['GET','POST'])
def api_reviews(request,pk):
    run=get_object_or_404(Run,pk=pk,experiment__owner=request.user)
    if request.method=='GET':return Response(list(Review.objects.filter(run=run,owner=request.user).values('id','detection_index','decision','note','created_at')))
    try:index=int(request.data.get('detection_index',-1))
    except (ValueError,TypeError):raise ValidationError('Invalid candidate index.')
    decision=request.data.get('decision')
    if decision not in {'confirmed','rejected','unresolved'}:raise ValidationError('Choose confirmed, rejected or unresolved.')
    if not 0<=index<len(run.result.get('detections',[])):raise ValidationError('Candidate index is outside this run.')
    review=Review.objects.create(owner=request.user,run=run,detection_index=index,decision=decision,note=str(request.data.get('note',''))[:2000])
    return Response({'id':review.pk,'decision':decision},status=201)

@api_view(['GET','POST'])
def api_settings(request):
    from auditstem.assistant import configuration_status
    config=RUNTIME_SETTINGS.setdefault(request.user.pk,{})
    if request.method=='POST':
        if not isinstance(request.data,Mapping):raise ValidationError('Settings input must be a JSON object.')
        provider=str(request.data.get('provider','auto'))
        if provider not in {'auto','local','openai','anthropic'}:raise ValidationError('Select auto, local, openai or anthropic.')
        key=str(request.data.get('api_key') or request.data.get('key') or '').strip()
        model=str(request.data.get('model','')).strip()
        if len(key)>1000 or len(model)>150:raise ValidationError('Invalid provider configuration.')
        config.update(provider=provider,model=model)
        if key:config['api_key']=key
        if request.data.get('clear_key'):config.pop('api_key',None)
    return Response({'provider':config.get('provider','auto'),'model':config.get('model',''),
        'key_configured':bool(config.get('api_key')),'api_key_configured':bool(config.get('api_key')),
        'environment':configuration_status(), 'key_storage':'Runtime memory only; cleared when server restarts.'})

def execute_tool(user,name,args):
    if name=='run_analysis':
        checkpoint=services.visible_checkpoints(user).first()
        experiment=services.create_experiment(user,{**args,'image_id':args.get('frame_id'),'checkpoint_id':checkpoint.pk if checkpoint else None})
        return {'experiment_id':experiment.pk,'status':experiment.status,'url':f'/experiments/{experiment.pk}/','experiment_url':f'/experiments/{experiment.pk}/',
            'model':checkpoint.name if checkpoint else 'Classical baseline (no trained weights)'}
    if name=='compare_runs':
        experiments=Experiment.objects.filter(pk__in=args.get('experiment_ids',[]),owner=user)
        if experiments.count()!=len(set(args.get('experiment_ids',[]))):raise ValidationError('An experiment is unavailable.')
        return {'experiments':[services.experiment_json(e) for e in experiments]}
    experiment=get_object_or_404(Experiment,pk=args.get('experiment_id'),owner=user)
    if name=='inspect_region':
        run=experiment.runs.filter(status='succeeded').first()
        index=int(args.get('detection_index',0))
        if not run or not 0<=index<len(run.result.get('detections',[])):raise ValidationError('Candidate is unavailable.')
        return {'experiment_id':experiment.pk,'candidate':run.result['detections'][index],
            'run_id':run.pk,'observed_fraction':run.result.get('observed_fraction'),
            'evidence_url':f'/api/runs/{run.pk}/artifacts/overlay/','status':'predicted_not_expert_confirmed'}
    if name=='export_report':
        if experiment.status!='succeeded':raise ValidationError('The experiment has not finished yet.')
        return {'report_url':f'/api/experiments/{experiment.pk}/report/','download_url':f'/api/experiments/{experiment.pk}/export/'}
    raise ValidationError('Unknown tool.')

@api_view(['GET','POST'])
def api_chat(request):
    if request.method=='GET':return Response(list(ChatMessage.objects.filter(owner=request.user).order_by('created_at').values('role','content','mode'))[-40:])
    if not isinstance(request.data,Mapping):raise ValidationError('Chat input must be a JSON object.')
    message=str(request.data.get('message','')).strip()
    if not message or len(message)>6000:raise ValidationError('Enter a message under 6,000 characters.')
    context=request.data.get('context') or {}
    if not isinstance(context,Mapping):raise ValidationError('Selected context must be a JSON object.')
    safe_context={}
    for key,model in [('dataset_id',Dataset),('frame_id',Frame),('experiment_id',Experiment)]:
        value=context.get(key) or request.data.get(key)
        if not value:continue
        try:
            obj=model.objects.get(pk=int(value))
            owner=obj.dataset.owner_id if model==Frame else obj.owner_id
            if owner!=request.user.pk:raise ValueError()
        except (ValueError,TypeError,model.DoesNotExist):raise ValidationError('Selected context is unavailable.')
        safe_context[key]=obj.pk
    safe_context['experiments']=[{'id':e.pk,'name':e.name,'status':e.status,'url':f'/experiments/{e.pk}/'}
        for e in Experiment.objects.filter(owner=request.user).order_by('-created_at')[:10]]
    history=list(ChatMessage.objects.filter(owner=request.user).order_by('-created_at')[:12].values('role','content'))[::-1]
    ChatMessage.objects.create(owner=request.user,role='user',content=message)
    config=RUNTIME_SETTINGS.get(request.user.pk,{})
    from auditstem.assistant import respond
    result=respond(message,history,safe_context,lambda name,args:execute_tool(request.user,name,args),
        provider=config.get('provider','auto'),model=config.get('model') or None,api_key=config.get('api_key'))
    ChatMessage.objects.create(owner=request.user,role='assistant',content=result['message'],mode=result['mode'])
    return Response(result)

@api_view(['GET'])
def api_health(request):
    import importlib.util
    return Response({'status':'ok','worker_mode':settings.JOB_MODE,'torch_available':bool(importlib.util.find_spec('torch')),
        'data_available':(settings.SAMPLE_DATA_ROOT/'image').exists()})
