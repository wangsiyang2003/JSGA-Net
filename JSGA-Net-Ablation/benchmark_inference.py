import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from review_support import new_directory, write_json


def load_weights(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    state = {(k[7:] if k.startswith('module.') else k):v for k,v in state.items()}
    model.load_state_dict(state, strict=True)


def image_tensor(rgb, size, normalize=True):
    rgb = rgb.resize((size,size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(rgb).copy()).permute(2,0,1).float()[None]/255
    if normalize:
        tensor = (tensor-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    return tensor.cuda()


def native(args, rgb):
    info = {}
    if args.method == 'full':
        project = Path(args.project).resolve()
        if not (project/'test_boundary.py').is_file():
            raise FileNotFoundError(f'--project must be your package root: {project}')
        os.chdir(project)
        sys.path.insert(0,str(project))
        sys.argv = [str(project/'benchmark_inference.py')]
        from args import get_parser
        base = get_parser(['--dataset',args.dataset]).parse_args(['--dataset',args.dataset])
        base.img_size, base.experiment, base.resume = args.size, 'full', args.checkpoint
        base.cross_attn_depth = 3
        if args.bert_path:
            base.ck_bert = base.bert_tokenizer = args.bert_path
        from checkpoint_utils import load_checkpoint, select_ema_weights, validate_architecture
        from test_boundary import load_models
        checkpoint = load_checkpoint(base.resume)
        validate_architecture(checkpoint, base)
        state, key, provenance = select_ema_weights(checkpoint)
        model, bert = load_models(base, checkpoint, state, torch.device('cuda'))
        del checkpoint, state
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(base.ck_bert)
        tokens = tokenizer(args.text, return_tensors='pt', padding='max_length', truncation=True, max_length=args.tokens)
        ids, mask = tokens.input_ids.cuda(), tokens.attention_mask.cuda()
        image = image_tensor(rgb,args.size)
        class Whole(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.segmentation, self.text_encoder = model, bert
            def forward(self):
                text = self.text_encoder(ids, attention_mask=mask, output_attentions=True)
                logits, _ = self.segmentation(image,text[0].permute(0,2,1),l_mask=mask,bert_attentions=text[-1])
                return logits.argmax(1)
        return Whole().eval(), dict(input_shapes=[list(image.shape)], token_shape=list(ids.shape),
                                   valid_tokens=int(mask.sum()), weights=f'EMA/{key}/{provenance}',
                                   parameters_segmentation=sum(p.numel() for p in model.parameters()),
                                   parameters_text_encoder=sum(p.numel() for p in bert.parameters()),
                                   timing_scope='BERT + complete segmentation forward + argmax; tokenization/image preprocessing excluded')
    if not args.repo:
        raise ValueError('--repo is required for an official external method.')
    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    sys.argv = [str(repo/'benchmark_inference.py')]
    provenance = repo/'SOURCE_PROVENANCE.json'
    if provenance.is_file():
        source = json.loads(provenance.read_text(encoding='utf-8'))
        info['source_commit'] = source['commit']
        info['source_repository'] = source['repository']
    else:
        try:
            top = subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True,stderr=subprocess.DEVNULL).strip()
            if Path(top).resolve() != repo:
                raise ValueError('Parent project commit is not the external model commit.')
            info['source_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError,ValueError):
            info['source_commit'] = 'not available; record archive/version separately'
    if args.method == 'lscf':
        from native_repo_imports import lscf_import_scope
        with lscf_import_scope(repo):
            return build_lscf(args,rgb,info)
    if args.method == 'rs2sam2':
        if not args.version:
            raise ValueError('--version must point to the official merged Hugging Face model/tokenizer folder.')
        from args import get_parser
        native_args = get_parser().parse_args([])
        native_args.inference = True
        native_args.get_pretrain = False
        native_args.version = args.version
        native_args.precision = 'fp32'
        from lib.referformer import build
        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
        model = build(native_args).cuda().eval()
        image = image_tensor(rgb,args.native_size)
        secondary = image_tensor(rgb,224)
        token_count = len(model.tokenizer(args.text).input_ids)
        class Whole(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model
            def forward(self):
                logits,_ = self.model(image,secondary,None,[args.text])
                return logits.argmax(1)
        info.update(input_shapes=[list(image.shape),list(secondary.shape)], valid_tokens=token_count,
                    weights='official merged pretrained folder',version=args.version,
                    timing_scope='Native tokenizer + complete BEiT3/SAM2/prompt/decoder + argmax; image preprocessing excluded',
                    precision_note='FP16 AMP with native explicit FP32 operations retained; SAM2 forward resets its master parameters to FP32',
                    native_resolution='Upstream hardcodes 1024 feature grids/output and 224 BEiT input; no false 512-compute claim')
        return Whole().eval(),info
    if args.method == 'rsrefseg2':
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmseg.utils import register_all_modules
        from mmseg.registry import MODELS
        from mmseg.structures import SegDataSample
        import refseg
        cfg = Config.fromfile(args.config or 'configs_RSRefSeg2/refsegrs_infer.py')
        if args.overrides:
            cfg.merge_from_dict(json.loads(Path(args.overrides).read_text(encoding='utf-8')))
        register_all_modules(init_default_scope=False)
        init_default_scope(cfg.get('default_scope','mmseg'))
        model = MODELS.build(cfg.model).cuda().eval()
        if args.checkpoint:
            load_weights(model,args.checkpoint)
        image = image_tensor(rgb,args.native_size,normalize=False)
        sample = SegDataSample()
        sample.set_metainfo(dict(text=args.text,ori_shape=(args.size,args.size),
                                 img_shape=(args.native_size,args.native_size),
                                 pad_shape=(args.native_size,args.native_size),padding_size=[0,0,0,0]))
        native_model = model
        class Whole(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = native_model
            def forward(self):
                return self.model(image,[sample.clone()],mode='predict')[0].pred_sem_seg.data
        proc = model.clip_text_encoder.processor(args.text,return_tensors='pt',padding=True,truncation=True,max_length=128)
        info.update(input_shapes=[list(image.shape)],valid_tokens=int(proc['input_ids'].numel()),
                    clip_resize=dict(model.clip_vision_encoder.processor.size),
                    weights='strict supplied checkpoint' if args.checkpoint else 'official foundation weights + random task-specific parameters; dry run only',
                    timing_scope='Native tokenizer + CLIP/SAM/prompter/decoder/predict postprocess; image decode/preprocessor excluded',
                    native_resolution='Native SAM input size recorded; CLIP internal resize retained')
        return Whole().eval(),info
    raise ValueError(args.method)


def build_lscf(args,rgb,info):
    import yaml
    from builder.ris import ris_model_builder
    from transformers import BertTokenizer
    config = Path(args.config or 'configs/refsegrs.yaml')
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    if cfg['model']['decoder']['type'] != 'FreqLAVTHead':
        raise ValueError('Select the official LSCF FreqLAVTHead configuration.')
    cfg['model']['backbone']['pretrained'] = None
    cfg['crop_size'] = args.size
    if args.bert_path:
        from language import BertModel
        def init_text_encoder(self, encoder_type):
            if encoder_type not in ('bert-base-uncased','bert-large-uncased'):
                raise ValueError(encoder_type)
            encoder = BertModel.from_pretrained(args.bert_path)
            encoder.pooler = None
            return encoder
        ris_model_builder.init_text_enc = init_text_encoder
    model = ris_model_builder(cfg)
    if args.checkpoint:
        load_weights(model,args.checkpoint)
    tokenizer = BertTokenizer.from_pretrained(args.bert_path or 'pretrained_weights/bert/bert-base-uncased')
    ids = tokenizer(args.text,return_tensors='pt',padding='max_length',truncation=True,max_length=args.tokens)
    tokens,mask = ids.input_ids.cuda(),ids.attention_mask.cuda()
    image = image_tensor(rgb,args.size)
    native_model = model.cuda().eval()
    class Whole(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = native_model
        def forward(self):
            return self.model(image,tokens,mask).argmax(1)
    import decoder.FreqFusion as frequency
    original = frequency.carafe
    def aligned(features,masks,*rest):
        dtype = torch.float16 if torch.is_autocast_enabled() else features.dtype
        return original(features.to(dtype).contiguous(),masks.to(dtype).contiguous(),*rest)
    frequency.carafe = aligned
    info.update(input_shapes=[list(image.shape)],token_shape=list(tokens.shape),valid_tokens=int(mask.sum()),
                weights='strict supplied checkpoint' if args.checkpoint else 'pretrained BERT, random task-specific/visual weights; dry run only',
                carafe='Native compiled CARAFE; AMP feature/mask aligned to FP16',
                timing_scope='Native full BERT/fusion/decoder forward + argmax; tokenization/image preprocessing excluded')
    return Whole().eval(),info


def measure(model, warmup, repeats, profile):
    for _ in range(warmup):
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            result = model()
        del result
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    wall, gpu = [], []
    for _ in range(repeats):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        start.record()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            result = model()
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter()-begin)*1000)
        gpu.append(start.elapsed_time(end))
        if not isinstance(result,torch.Tensor) or not result.numel():
            raise ValueError('Native adapter did not produce a nonempty final prediction tensor.')
        output_shape = list(result.shape)
        del result
    report = dict(latency_wall_ms=dict(mean=float(np.mean(wall)),median=float(np.median(wall)),
                    p95=float(np.percentile(wall,95)),std=float(np.std(wall))),
                  gpu_event_ms_mean=float(np.mean(gpu)),latency_wall_ms_samples=wall,
                  output_shape=output_shape,static_allocated_bytes=base,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  GFLOPs_total=None,flops_note='Not claimed complete: PyTorch profiler counts selected ATen operations, not all custom DCNv4/CARAFE/attention operations.')
    if profile:
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True) as profiler:
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                    result = model()
                torch.cuda.synchronize()
            events = profiler.key_averages()
            report['GFLOPs_counted_aten_partial'] = sum(e.flops or 0 for e in events)/1e9
            report['operator_inventory'] = [e.key for e in events]
            del result
        except Exception as error:
            report['flops_profile_error'] = repr(error)
    return report


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Native benchmarks must run on the CUDA server; no synthetic CPU timing is substituted.')
    if args.method == 'full' and not args.checkpoint:
        raise ValueError('Full requires its existing EMA --checkpoint.')
    if args.native_size != 1024 and args.method in ('rs2sam2','rsrefseg2'):
        raise ValueError('These official SAM2 graphs require native1024; do not bypass their native image path.')
    for name in ('checkpoint','repo','version','overrides','project','image'):
        value = getattr(args,name)
        if value:
            setattr(args,name,str(Path(value).resolve()))
    if args.bert_path and Path(args.bert_path).exists():
        args.bert_path = str(Path(args.bert_path).resolve())
    root = Path(args.output_dir).resolve()
    directory = new_directory(root,args.method+'_efficiency')
    rng = np.random.default_rng(args.seed)
    rgb = Image.open(args.image).convert('RGB') if args.image else Image.fromarray(rng.integers(0,256,(args.size,args.size,3),dtype='uint8'))
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model,metadata = native(args,rgb)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    params = list(model.parameters())
    report = dict(method=args.method,gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),
                  precision='CUDA FP16 AMP; native explicit casts retained',batch_size=1,
                  external_source_size=args.size,raw_image_size=list(rgb.size),text=args.text,
                  source='real image' if args.image else 'deterministic random image; architecture dry run, not accuracy',
                  parameters_total=sum(p.numel() for p in params),parameters_trainable=sum(p.numel() for p in params if p.requires_grad),
                  warmup=args.warmup,repeats=args.repeats,**metadata)
    write_json(directory/'configuration.json',report)
    report.update(measure(model,args.warmup,args.repeats,args.profile_flops))
    write_json(directory/'benchmark.json',report)
    console = {key:value for key,value in report.items()
               if key not in ('operator_inventory','latency_wall_ms_samples')}
    print(json.dumps(console,ensure_ascii=False,indent=2))
    print(f'Saved: {directory / "benchmark.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',required=True,choices=['full','lscf','rsrefseg2','rs2sam2'])
    parser.add_argument('--repo',default='')
    parser.add_argument('--project',default='.',help='Experiment package root; required only by Full')
    parser.add_argument('--checkpoint',default='')
    parser.add_argument('--config',default='')
    parser.add_argument('--version',default='')
    parser.add_argument('--overrides',default='',help='RSRefSeg2 dotted-key config overrides JSON, e.g. model.backbone.cache_dir')
    parser.add_argument('--bert-path',default='')
    parser.add_argument('--dataset',default='rrsisd',choices=['refsegrs','rrsisd','risbench'])
    parser.add_argument('--image',default='')
    parser.add_argument('--size',type=int,default=512)
    parser.add_argument('--native-size',type=int,default=1024)
    parser.add_argument('--text',default='the small building on the left side of the image')
    parser.add_argument('--tokens',type=int,default=20)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--repeats',type=int,default=100)
    parser.add_argument('--seed',type=int,default=2401)
    parser.add_argument('--profile-flops',action='store_true')
    parser.add_argument('--output-dir',default='outputs/efficiency')
    args = parser.parse_args()
    if min(args.size,args.tokens,args.repeats) < 1 or args.warmup < 1:
        parser.error('Positive size/tokens/repeats/warmup required.')
    main(args)
