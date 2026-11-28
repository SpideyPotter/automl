"""Generate editable slides and matching portable previews; no project code changes."""
import sys
sys.path.insert(0, '/tmp/automl-presentation-deps')
import json
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

OUT = Path(__file__).resolve().parent
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(16), Inches(9)
BG, FG, MUTED, PANEL, TEAL, ORANGE = '#101D2B', '#F2F3EA', '#A8B9C7', '#1B2D3F', '#62DCC5', '#FFBA78'
slides, pages, notes = [], [], []
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

def rgb(c): return RGBColor.from_string(c.lstrip('#'))
def font(size, bold=False): return ImageFont.truetype(BOLD if bold else FONT, round(size*100/72))

def box(x,y,w,h,fill=PANEL,line=None,radius=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background() if not line else None
    if line: shape.line.color.rgb = rgb(line)
    draw.rectangle((round(x*100),round(y*100),round((x+w)*100),round((y+h)*100)), fill=fill)
    return shape

def txt(x,y,w,h,text,size=22,color=FG,bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf=shape.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    f=font(size,bold); line_h=size*100/72*1.18
    all_lines=[]
    for raw in text.split('\n'):
        lines=[]; current=''
        for word in raw.split():
            candidate=(current+' '+word).strip()
            if f.getlength(candidate)>w*100 and current:
                lines.append(current); current=word
            else: current=candidate
        lines.append(current); all_lines.extend(lines)
    if len(all_lines)*line_h > h*100+5:
        raise ValueError(f'Text overflow on slide {len(slides)}: {text[:60]}')
    for i,line in enumerate(all_lines):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line; p.font.name='DejaVu Sans'; p.font.size=Pt(size)
        p.font.bold=bold; p.font.color.rgb=rgb(color)
        p.space_before=Pt(0); p.space_after=Pt(0); p.line_spacing=1.18
        draw.text((round(x*100),round(y*100+i*line_h)),line,font=f,fill=color,stroke_width=0)
    return shape

def new(section,title,sub=''):
    global slide, im, draw
    slide=prs.slides.add_slide(prs.slide_layouts[6]); slides.append(slide)
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb=rgb(BG)
    im=Image.new('RGB',(1600,900),BG); draw=ImageDraw.Draw(im)
    box(.55,.52,.13,.25,TEAL)
    txt(.85,.48,14,.4,section.upper(),12,TEAL,True)
    txt(.8,1.1,14.4,1.25,title,32,FG,True)
    if sub: txt(.83,2.35,14.3,.75,sub,17,MUTED)
    txt(.82,8.53,13,.25,'AutoMl  /  IDTS project  /  Project review',10,MUTED)
    txt(14.55,8.48,.7,.35,f'{len(slides):02}',13,TEAL,True)

def end(note,source=''):
    if source: txt(.83,8.03,14.2,.35,source,10,MUTED)
    slide.notes_slide.notes_text_frame.text=note
    pages.append(im.copy()); notes.append((len(slides),slide.shapes[2].text,note,source))

def card(x,y,w,h,kicker,body,accent=TEAL):
    box(x,y,w,h)
    box(x,y,.045,h,accent)
    txt(x+.25,y+.25,w-.5,.65,kicker,21,accent,True)
    txt(x+.25,y+.95,w-.5,h-1.05,body,16 if h < 2.1 else 18)

def banner(text,y=7.1):
    box(.82,y,14.35,.65,TEAL)
    txt(1.05,y+.14,13.9,.42,text,17,BG,True)

def table(headers,rows,widths,y=3.15,row_h=.76):
    x=.83
    for hd,w in zip(headers,widths):
        box(x,y,w,.62,TEAL); txt(x+.15,y+.14,w-.3,.35,hd,14,BG,True); x+=w
    for r,row in enumerate(rows):
        x=.83
        for cell,w in zip(row,widths):
            box(x,y+.65+r*row_h,w,row_h-.035,PANEL)
            txt(x+.15,y+.79+r*row_h,w-.3,row_h-.2,cell,15,FG)
            x+=w

new('01 / Motivation','AutoMl','Automating model training and experiment management')
txt(.85,3.35,9.4,2.1,'Less repetitive setup.\nMore time for research.',39,FG,True)
txt(.88,6.15,9.2,.85,'Dataset link → validated experiments → comparable results',20,TEAL)
box(11.25,3.1,3.85,3.9)
txt(11.55,3.45,3.2,.45,'CURRENT FOUNDATION',12,TEAL,True)
txt(11.55,4.2,3.15,2.2,'Image detection\nMultiple model families\nShared GPU execution\nLive results',21)
end('Opening: Researchers want to test ideas, but repeatedly spend attention preparing data, changing scripts, waiting for a GPU, checking runs, and collecting results. AutoMl automates that operational loop. The implemented foundation is image object detection. The longer-term vision is to extend the same workflow to additional tasks and modalities. Suggested presentation time: 12–15 minutes, with references and evaluation as backup.')

new('02 / Problem','Every new experiment repeats the same work','An idea has to pass through preparation, execution, monitoring, and comparison.')
for x,k,b in [( .83,'01  Prepare','Download data\nInspect labels\nFix paths and splits'),(4.48,'02  Configure','Edit training code\nChoose weights\nCheck dependencies'),(8.13,'03  Supervise','Wait for a GPU\nWatch logs\nDiagnose failures'),(11.78,'04  Compare','Collect metrics\nFind checkpoints\nRecord settings')]:
    card(x,3.45,3.38,2.85,k,b)
banner('A repeated operational loop competes with time spent on the research question.')
end('Walk through a typical experiment. A researcher starts with a question, such as whether another detector improves results on a dataset. Much of the repeated work is around the training call. These are qualitative pain points motivating the project; we have not measured a percentage of researcher time wasted. Training itself is productive computation, while repeated setup and intervention are the opportunities for automation.','Background: Sculley et al., Hidden Technical Debt in Machine Learning Systems, NeurIPS 2015.')

new('03 / Bottleneck','Waiting has more than one cause','Separate human effort, GPU computation, and resource availability.')
card(.83,3.35,4.55,2.85,'Repeated human effort','Script changes, data conversion, manual restarts, and result collection.')
card(5.68,3.35,4.55,2.85,'Unattended compute','Training needs time. The researcher should be able to leave a prepared queue running.')
card(10.53,3.35,4.63,2.85,'Queue and failure delays','A busy GPU or a late configuration error delays the next useful result.',ORANGE)
banner('Goal: reduce intervention and avoidable delay while keeping GPU work observable.')
end('Automation does not guarantee faster epochs or eliminate waiting on a shared GPU. It can let experiments run without repeated manual launches, catch selected errors earlier, and make queue state visible. On the current one-GPU configuration, experiments run sequentially, so total training time still accumulates across runs. Avoid claiming a measured speedup until we run a controlled comparison.')

new('04 / Direction','From manual scripts to an MLOps workflow','MLOps applies automation and operational discipline to the machine-learning lifecycle.')
card(.83,3.35,6.95,3.1,'Manual workflow','Prepare → edit → launch → check → copy results\nRepeat those steps for the next experiment.',ORANGE)
card(8.08,3.35,7.08,3.1,'Automated workflow','Define a study → submit experiments\nThe system prepares, queues, tracks, and reports.')
banner('Our scope today: training orchestration and experiment management.')
end('Use MLOps as the umbrella term for the development-operations direction. The project automates parts of the experimental training lifecycle: validation, scheduling, execution, artifact collection, and analysis. Full production MLOps also includes model serving, deployment controls, and monitoring of deployed model quality. Those are future work here. The name AutoMl is the project name; the current system runs user-selected experiments rather than performing automatic architecture or hyperparameter search.','Background: Google Cloud, MLOps: Continuous delivery and automation pipelines in machine learning.')

new('05 / Engineering challenge','Dataset source, format, and modality are different','A download connector alone cannot make every dataset trainable.')
table(['Dimension','Examples','What must change'],[
    ['Source','HTTP archive, Roboflow, Hugging Face','Download, access, caching'],
    ['Annotation format','YOLO, COCO JSON, Pascal VOC XML','Parse labels, map classes, convert boxes'],
    ['Modality / task','Image detection, text, audio','Preprocessing, model inputs, evaluation'],
],[3.1,5.25,6],row_h=.95)
banner('Current adapters normalize supported detection formats; audio and text need new task pipelines.')
end('This distinction explains why generalizing the project is difficult. A source is where data comes from. A format is how samples and labels are represented. A modality is the kind of signal; a task describes the prediction problem. YOLO, COCO detection, and VOC detection are implemented format adapters, all within image object detection. Adding a Hugging Face download connector does not by itself add text or audio training.')

new('06 / Engineering challenge','One workflow, different data requirements','The interface can be shared; validation and evaluation must follow the task.')
table(['Modality','Preparation challenges','Task metrics','Status'],[
    ['Images','Boxes, class IDs, image paths, splits','Detection mAP','Implemented: detection'],
    ['Text','Tokenization, length limits, label schema','F1 / task-specific','Future extension'],
    ['Audio','Sampling rate, duration, transcripts / labels','WER / task-specific','Future extension'],
],[1.65,6.05,3.3,3.35],row_h=1.0)
txt(.88,7.25,14,.5,'Example: audio preprocessing must match the sample rate expected by the model.',17,TEAL)
end('Explain the extension requirements without implying these modalities are already implemented. Text classification, language generation, audio classification, and speech recognition have different inputs and metrics. WER applies to speech recognition, while audio classification could use accuracy or F1. A future task contract must select preprocessing, model compatibility, and metrics together. The Hugging Face audio guide demonstrates matching audio sampling rate to the model.','Source: Hugging Face Transformers documentation, Audio classification.')

new('07 / Engineering challenge','Different model families need different training adapters','A common experiment record sits above framework-specific training code.')
table(['Model family','Training engine','Handled by adapter'],[
    ['YOLO','Ultralytics','Checkpoint loading and training options'],
    ['RT-DETR L / X','Ultralytics RTDETR loader','Transformer detector and family defaults'],
    ['Faster R-CNN / RetinaNet / FCOS','Torchvision','Class heads, label offsets, training / AP'],
],[4.45,3.55,6.35],row_h=.95)
banner('Common output: epoch events, final metrics, status, and checkpoints.')
end('All five listed detection families have code support. RT-DETR is already a transformer-based image detector; this is distinct from claiming general Hugging Face Transformers or language-model training. The catalog checks model-engine compatibility and supported options before queueing. Torchvision uses a separate adapter with class-head initialization and background-label handling. Evaluation implementations differ across engines; close benchmark comparisons need a common evaluator.','Model background: Ultralytics RT-DETR documentation. Project evidence: automl/training/catalog.py and adapters.')

new('08 / Proposed system','Dataset link in. Tracked experiments out.','Researchers describe the experiment; the system manages its execution.')
for x,k,b in [(.83,'1  Create a study','Register a dataset once.\nInspect validation and class statistics.'),(5.68,'2  Add experiments','Choose models and hyperparameters.\nQueue additional runs over time.'),(10.53,'3  Review evidence','Watch logs and curves.\nCompare runs and download weights.')]:
    card(x,3.45,4.63,3.05,k,b)
banner('A study groups experiments around one prepared dataset.')
end('A study is the workspace for one dataset. An experiment is one model configuration trained against that dataset. Multiple experiments reuse the prepared data and appear in one leaderboard. The system already exposes this flow through a browser and an API. Users still choose the dataset, models, and experiment settings.')

new('09 / System design','Separate orchestration from GPU execution','The control plane manages work; adapters execute training.')
for x,w,hd,body in [(.83,3.25,'Browser / API','Studies • experiments\nLogs • curves • reports'),(4.75,4.65,'Control plane','FastAPI + SQLite\nPreparation + scheduler'),(10.07,5.08,'Execution backend','Local subprocess OR\nKubernetes GPU pod')]:
    card(x,3.4,w,1.95,hd,body)
txt(4.18,4.15,.5,.5,'→',25,TEAL,True); txt(9.5,4.15,.5,.5,'→',25,TEAL,True)
box(4.75,5.8,10.4,1.3)
txt(5.02,6.03,9.9,.4,'Shared run directory: config → logs / events / summary / status',18,TEAL,True)
txt(5.02,6.55,9.9,.35,'Persistent artifacts feed live updates back to the browser through SSE.',15,MUTED)
end('Trace one request. FastAPI stores the study and experiment in SQLite. Dataset preparation runs on the host. The scheduler selects eligible queued runs and calls a backend. Local development uses a subprocess, while the DGX profile uses a long-lived GPU pod. A shared run directory is the interface between orchestration and training. The API reads persisted output and streams updates to the browser through server-sent events. This diagram is simplified; it groups the dataset and training adapters into their corresponding layers.')

new('10 / Execution flow','Validate first, then queue and execute','Selected errors can be caught before a run is submitted to the GPU.')
steps=[('01','Fetch + cache','Download the source once per cached URL.'),('02','Detect + validate','Normalize supported formats; check labels and splits.'),('03','Check experiment','Validate engine options and prepare model weights.'),('04','Schedule + train','Wait for capacity; launch through the selected backend.'),('05','Record + compare','Persist metrics and checkpoints; update the study.')]
for i,(num,hd,body) in enumerate(steps):
    y=3.15+i*.86
    txt(.9,y,.6,.4,num,18,TEAL,True); txt(1.7,y,4,.5,hd,20,FG,True)
    txt(6,y,8.9,.55,body,18,MUTED)
end('Explain the lifecycle rather than API endpoints. Registration downloads and prepares data, including COCO or VOC conversion when supported. Experiments are checked for engine compatibility and supported configuration; weights are prepared on the control plane. A queued experiment can launch when its dataset is ready and execution capacity exists. Runtime failures can still occur, including memory exhaustion. Missing validation images require an explicit user-selected repair action; the system does not silently invent an evaluation split.')

new('11 / Design choices','Design decisions follow the shared-GPU constraint','Keep the control plane light and the experiment record durable.')
card(.83,3.3,6.95,1.95,'Reuse one GPU pod','Reduce repeated setup between experiments.')
card(8.08,3.3,7.08,1.95,'Persist output as files','Logs and results survive executor replacement.')
card(.83,5.55,6.95,1.95,'Configure the environment','Profiles describe cluster resources and storage.')
card(8.08,5.55,7.08,1.95,'Keep backend interfaces small','Use the same workflow locally and on Kubernetes.')
end('The DGX setup uses a long-lived pod instead of a fresh Kubernetes Job for every experiment. That reduces repeated setup, but the pod holds its GPU slice while it exists; optional idle shutdown releases it after the queue drains and the idle interval passes. Run artifacts live on shared storage rather than only in pod logs. Profiles carry cluster-specific settings. The local stub follows the same artifact contract so control-plane development does not need a GPU. These are design reasons, not measured overhead reductions.')

new('12 / Reliability','Make waiting and failure understandable','A visible state and a durable record matter as much as a successful launch.')
table(['Concern','Current behavior'],[
    ['Queue visibility','Shows experiment state and queue position.'],
    ['Failure diagnosis','Maps known failures to practical next actions.'],
    ['Restart recovery','Reconciles existing processes and terminal output.'],
    ['Scheduler ownership','One scheduler owner per workspace via filesystem lock.'],
    ['Monitoring','Prometheus metrics and a Grafana dashboard definition.'],
],[3.65,10.7],row_h=.74)
end('The scheduler tracks queued, submitted, running, and terminal states, and reconciles interrupted work after restart. Known failures include out-of-memory conditions and invalid model weights. A filesystem lock prevents duplicate scheduler ownership in the current single-control-plane design; it is not distributed leader election. Monitoring exposes database state, scheduler errors, and capacity. GPU utilization needs a separate exporter. Hung live trainers still require cancellation; automatic training heartbeat and checkpoint resume are future work.')

new('13 / Results and analysis','Turn experiment output into usable evidence','Results stay attached to the configuration that produced them.')
card(.83,3.4,4.55,3.5,'Observe','Live training logs\nLoss and mAP curves\nRun state and progress')
card(5.68,3.4,4.55,3.5,'Compare','Study leaderboard\nPer-class performance\nDuration and model metadata')
card(10.53,3.4,4.63,3.5,'Investigate','Deterministic study report\nTool-grounded assistant\nCheckpoint download')
txt(.9,7.4,14,.4,'A short run can show learning speed without establishing the best final model.',17,ORANGE)
end('The study report computes findings from recorded metrics, including convergence cautions and suggested experiments. An optional language-model assistant can call allow-listed tools to discuss the results, but its prose is not mechanically verified. Treat recorded metrics and the deterministic report as the evidence. Cost metrics such as GFLOPs are available only where reported and are not measured deployment latency. The dataset hash currently used is a URL cache key, not a content fingerprint, so do not claim immutable dataset versioning.')

new('14 / Current progress','The core training workflow is implemented','Progress is based on repository inspection; deployment and benchmarks are separate evidence.')
table(['Area','Implemented in current code'],[
    ['Dataset preparation','Fetchers; YOLO / COCO / VOC detection adapters; explicit split repair.'],
    ['Model integration','YOLO, RT-DETR, Faster R-CNN, RetinaNet, FCOS.'],
    ['Orchestration','Studies, queue, local / Kubernetes backends, recovery, cancellation.'],
    ['User experience','Browser UI, live metrics, leaderboard, reports, best weights.'],
    ['Operations','Profiles, scheduler ownership, Prometheus / Grafana definitions.'],
],[3.65,10.7],row_h=.74)
end('This is an implementation-status slide, not a claim that every path has been benchmarked on the cluster. README documentation reports HTTP, Roboflow, and Hugging Face end-to-end checks, while Google Drive is implemented but untested. Training tests include opt-in real GPU checks. The current environment test outcome is recorded in the companion guide once the test run finishes. No new live GPU training or deployment is performed for this presentation.')

new('15 / Demonstration','Show one complete research workflow','Suggested live demonstration: use a prepared study and retain a completed run as backup.')
for i,(h,b) in enumerate([
    ('Register data','Show format detection and dataset statistics.'),
    ('Queue two families','Add a YOLO and RT-DETR experiment to the same study.'),
    ('Inspect a run','Show queue state, live logs, curves, and resolved settings.'),
    ('Compare and export','Open the leaderboard and report; download best weights.'),
]):
    y=3.2+i*1.03
    txt(.9,y,.5,.5,str(i+1),22,TEAL,True); txt(1.65,y,4,.55,h,22,FG,True)
    txt(6,y,9,.6,b,19,MUTED)
end('This slide is a demo plan, not a fabricated result. Preload a small valid dataset and keep at least one finished run available. Do not ask the audience to wait for a full training run. Show the same prepared dataset being reused by two model families, then inspect an existing run and checkpoint. If using the local stub, explicitly say it demonstrates orchestration with simulated training output, not real model learning. Real metric comparisons should use completed GPU runs.')

new('16 / Evaluation plan','Measure the time and reliability benefits','Validate the automation benefit with the same experiments and compute budget.')
table(['Question','Measure','Comparison'],[
    ['Less manual work?','Hands-on setup + intervention minutes','Manual scripts vs AutoMl'],
    ['Earlier error detection?','Failed configurations caught pre-launch','Same invalid input cases'],
    ['More reliable execution?','Completion, recovery, artifact retention','Restart and failure scenarios'],
    ['Useful model selection?','Quality + duration + measured latency','Fixed splits, seeds, evaluator'],
],[3.5,6.1,4.75],row_h=.88)
txt(.9,7.55,14,.4,'No time-saving percentage or accuracy improvement is claimed before measurement.',16,ORANGE)
end('Use this as a backup slide if time is short. Run the same fixed experiment list manually and through the system, recording active human time separately from wall-clock and GPU time. Evaluate selected invalid inputs and restart scenarios with identical conditions. Repeat trials where practical and report variation. For cross-engine accuracy comparisons, use consistent data splits and a common evaluator; equal epochs alone do not establish equal compute. Measure deployment latency on the target device rather than inferring it from GFLOPs.')

new('17 / Limitations','Current boundaries define the next engineering work','The foundation is image object detection on a shared training environment.')
card(.83,3.35,6.95,3.45,'Current limits','Audio and text tasks are not implemented.\nSingle-GPU runs remain sequential.\nCross-engine evaluation differs.\nAutomatic checkpoint resume is absent.',ORANGE)
card(8.08,3.35,7.08,3.45,'Operational boundaries','Single control plane per workspace.\nNo production model serving pipeline.\nNo automated hyperparameter search.\nNo measured productivity speedup yet.')
end('Be direct about what remains. More capacity can be configured when hardware exists, but distributed training, scheduling policy, and multi-user control require additional engineering. The current filesystem lock does not support replicated control-plane ownership. A language assistant is an analysis interface, not an autonomous experiment agent. The artifact URL cache key does not guarantee dataset content identity; stronger versioning is a suitable future improvement.')

new('18 / Future scope','Extend through explicit task and execution contracts','Suggested roadmap, ordered by dependencies rather than promised dates.')
for x,k,b in [(.83,'Next: strengthen evidence','Common evaluation\nControlled time study\nContent-based dataset versions\nHeartbeat and checkpoint resume'),(5.68,'Then: add task pipelines','Task capability registry\nText tokenization and metrics\nAudio preprocessing and metrics\nBroader transformer integrations'),(10.53,'Later: expand operations','Multi-GPU scheduling\nAutomated experiment search\nModel registry and serving\nDeployment and drift feedback')]:
    card(x,3.35,4.63,3.75,k,b)
end('This is a proposed sequence, not an existing implementation or a committed schedule. First strengthen experimental evidence and reliability. Then introduce task-specific contracts for preprocessing, compatible models, training, and evaluation before adding text or audio adapters. Multi-modal support here means supporting multiple data modalities through separate task pipelines; joint image-text-audio models would be an additional extension. Production serving, registry integration, and drift-triggered retraining expand the lifecycle beyond the current training scope.')

new('19 / Closing','Automate the experiment loop','Keep researchers focused on hypotheses, evaluation, and the next idea.')
txt(.9,3.45,14.1,1.4,'Prepare once. Queue experiments.\nKeep the evidence together.',37,FG,True)
txt(.92,5.55,13.7,1.2,'Today: multi-model image detection workflow.\nNext: measured benefits, stronger reliability, and additional task pipelines.',22,TEAL)
end('Close by returning to the original pain point. The contribution is a reusable operational layer around model training: supported datasets are prepared, user-selected experiments are queued, execution is tracked, and results are collected in one place. The current foundation demonstrates this for image object detection across multiple model families. Thank the audience and invite discussion of the architecture, implementation progress, or next task pipeline.')

new('20 / References','Sources and implementation evidence','External sources support the framing; repository code establishes project scope.')
refs=[
 ('Sculley et al. / NeurIPS 2015','Hidden Technical Debt in Machine Learning Systems','https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/'),
 ('Google Cloud / Architecture Center','MLOps: Continuous delivery and automation pipelines in machine learning','https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning'),
 ('Ultralytics / Model documentation','RT-DETR: transformer-based object detection','https://docs.ultralytics.com/models/rtdetr/'),
 ('Hugging Face / Transformers documentation','Audio classification: preprocessing and sampling-rate requirements','https://huggingface.co/docs/transformers/main/tasks/audio_classification'),
]
for i,(name,desc,url) in enumerate(refs):
    y=3.1+i*.95
    txt(.9,y,4.65,.6,name,17,TEAL,True)
    t=txt(5.55,y,9.4,.65,desc,17)
    t.text_frame.paragraphs[0].runs[0].hyperlink.address=url
txt(.9,7.3,14,.55,'Project: README.md; automl/{datasets,training,backends,analysis,api}; scheduler.py; tests/.',14,MUTED)
end('All external entries on this slide are clickable in PowerPoint. Source URLs are also included in the companion Markdown guide. The technical-debt paper supports the claim that substantial engineering surrounds model code. Google Cloud supplies the MLOps lifecycle framing. Ultralytics documents the RT-DETR family. Hugging Face demonstrates audio-specific preprocessing. None establishes a measured productivity improvement for this project.')

prs.save(OUT/'AutoMl-project-presentation.pptx')
pages[0].save(OUT/'AutoMl-project-presentation.pdf',save_all=True,append_images=pages[1:],resolution=130)
pages[8].save(OUT/'architecture-preview.png')
thumb=Image.new('RGB',(1200,5*190), '#D8DFE4')
for i,p in enumerate(pages):
    p.thumbnail((288,162)); x=(i%4)*300+6; y=(i//4)*190+6
    thumb.paste(p,(x,y)); ImageDraw.Draw(thumb).text((x,y+165),str(i+1),fill='#101D2B')
thumb.save(OUT/'slide-overview.jpg',quality=92)
guide=['# AutoMl — presentation and speaker notes','',
       'Suggested length: 12–15 minutes. Slides 16 and 20 can be used as backup. Prepared from the current project repository on 26 October 2026.', '',
       '## Central argument', '',
       'Researchers repeat data preparation, script configuration, run supervision, and comparison for each experiment. AutoMl automates that operational loop. The implemented scope is image object detection across several model families; audio, text, automatic search, and production serving are future work.', '',
       '## Opening script', '',
       '“Suppose I want to compare two models on the same dataset. Before I can compare them, I need to check the dataset, configure the training code, find GPU capacity, launch the runs, monitor failures, and collect results. When I repeat this across models and settings, I repeat much of that operational work. Our project turns those steps into one managed workflow, so researchers can spend more of their attention on the experiment itself.”', '',
       '## Accuracy of claims', '',
       '- Do not claim training epochs become faster or that single-GPU runs execute in parallel.',
       '- RT-DETR is implemented transformer-based detection; general text/audio Transformers training is future scope.',
       '- No measured time savings, model-quality improvement, or novel learning algorithm is claimed.',
       '- Implemented support, passing control-plane tests, and successful real GPU training are separate evidence.',
       '- URL-based dataset caching is implemented; immutable content versioning is future scope.',
       '- Use a common evaluator for controlled cross-engine benchmark comparisons.', '',
       '## Verification', '',
       'On 26 October 2026, the focused dataset-adapter and model-catalog checks passed (6 tests). The full suite and a broader follow-up stalled and were interrupted; no complete-suite pass is claimed. No real GPU training or external deployment was run for the presentation. The generated PowerPoint was reopened and checked for 20 slides, speaker notes on every slide, valid archive structure, and shapes within slide bounds. The slide overview was visually inspected. The PDF is a rendered copy; the PowerPoint contains editable text and shapes.', '',
       '## Slide-by-slide speaker notes', '']
for n,title,note,source in notes:
    guide.extend([f'### {n:02}. {title}','',note,''])
    if source: guide.extend([source,''])
guide.extend(['## External references',''])
for name,desc,url in refs: guide.extend([f'- [{name}: {desc}]({url})'])
(OUT/'presentation-guide.md').write_text('\n'.join(guide)+'\n')
(OUT/'slide-manifest.json').write_text(json.dumps({'slides':len(slides),'size':'16:9','notes':True,'references':[x[2] for x in refs]},indent=2)+'\n')
print(f'Created {len(slides)} slides with speaker notes, PowerPoint, PDF, and previews in {OUT}')
