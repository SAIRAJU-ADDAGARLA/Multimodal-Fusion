import { ArrowRight, BrainCircuit, Eye, FlaskConical, Layers, Microscope, ShieldAlert } from 'lucide-react';
import { AlertBox, Badge, Button, Card } from '@/components/ui';
import type { PageId } from '@/types/api';

const OBJECTIVES = [
  {
    icon: Layers,
    title: 'Patch-Level Multimodal Fusion',
    desc: 'Extract ResNet50 / ViT patch embeddings from H&E and IHC slides independently and fuse them with a bidirectional Cross-Attention Transformer.',
    target: 'Target: Cosine Similarity > 0.85 (measured on real data)',
  },
  {
    icon: BrainCircuit,
    title: 'Enhanced Cancer Grading',
    desc: 'Compare a single-modality H&E-only baseline against the multimodal H&E + IHC fusion network using patient-level leakage-free splits.',
    target: 'Target: ≥ 10% improvement over baseline',
  },
  {
    icon: FlaskConical,
    title: 'Biomarker Prediction & XAI',
    desc: 'Support HER2, Ki-67, and PD-L1 classification heads with Grad-CAM++, SHAP-compatible attributions, and cross-attention patch maps.',
    target: 'Dataset-dependent labels reported honestly',
  },
];

const PIPELINE = [
  'H&E + IHC Upload',
  'QC & Stain Norm',
  'Patch Extraction',
  'Alignment Check',
  'ResNet50 Encoders',
  'Cross-Attention',
  'Grade & Biomarkers',
  'XAI & PDF Report',
];

const TECH_STACK = [
  'React 18 + TypeScript',
  'Vite + Tailwind CSS',
  'Recharts + Lucide',
  'FastAPI + Uvicorn',
  'SQLAlchemy + SQLite',
  'PyTorch + Torchvision',
  'ResNet50 / ViT',
  'Cross-Attention Transformer',
  'OpenCV + Pillow',
  'Grad-CAM++ / SHAP',
  'ReportLab PDF',
  'Google Colab GPU',
];

export function LandingPage({ onNavigate }: { onNavigate: (page: PageId) => void }) {
  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-3xl border border-border bg-gradient-to-br from-navy via-navy-light to-teal-dark p-8 text-white shadow-lg lg:p-12">
        <div className="relative z-10 max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/10 px-3.5 py-1 text-xs font-medium backdrop-blur-sm">
            <Microscope className="h-3.5 w-3.5 text-teal-light" />
            Final-Year CSE Research Prototype
          </div>
          <h1 className="text-3xl font-semibold leading-tight tracking-tight lg:text-4xl">
            Multimodal Fusion of H&amp;E and IHC Histopathology Images
          </h1>
          <p className="text-sm leading-relaxed text-slate-200 lg:text-base">
            An end-to-end digital pathology AI workbench combining morphological Hematoxylin &amp; Eosin (H&amp;E)
            slides with molecular Immunohistochemistry (IHC) stains using a Cross-Attention Transformer for
            enhanced cancer grading, biomarker prediction (HER2, Ki-67, PD-L1), and explainable visual analytics.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Button variant="secondary" size="lg" onClick={() => onNavigate('upload')}>
              Start Analysis <ArrowRight className="h-4 w-4" />
            </Button>
            <Button
              variant="outline"
              size="lg"
              className="border-white/30 bg-white/10 text-white hover:bg-white/20"
              onClick={() => onNavigate('dashboard')}
            >
              Open Dashboard
            </Button>
          </div>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        {OBJECTIVES.map((obj) => {
          const Icon = obj.icon;
          return (
            <Card key={obj.title} className="space-y-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal/10 text-teal">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-base font-semibold text-navy dark:text-white">{obj.title}</h3>
              <p className="text-xs leading-relaxed text-muted-foreground">{obj.desc}</p>
              <Badge variant="navy">{obj.target}</Badge>
            </Card>
          );
        })}
      </section>

      <Card className="space-y-4">
        <div className="flex items-center gap-2">
          <Eye className="h-5 w-5 text-teal" />
          <h3 className="text-base font-semibold text-navy dark:text-white">How the AI Pipeline Works</h3>
        </div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {PIPELINE.map((step, idx) => (
            <div
              key={step}
              className="flex items-center gap-2.5 rounded-xl border border-border bg-muted/40 px-3 py-2.5 text-xs font-medium"
            >
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-navy text-[11px] font-semibold text-white dark:bg-teal">
                {idx + 1}
              </span>
              <span>{step}</span>
            </div>
          ))}
        </div>
      </Card>

      <Card className="space-y-3">
        <h3 className="text-base font-semibold text-navy dark:text-white">Technology Stack</h3>
        <div className="flex flex-wrap gap-2">
          {TECH_STACK.map((tech) => (
            <Badge key={tech} variant="muted">
              {tech}
            </Badge>
          ))}
        </div>
      </Card>

      <AlertBox tone="amber" title="Academic Research Disclaimer">
        <div className="flex items-start gap-2">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            This application is developed strictly for academic research and education. No outputs from this system
            constitute clinically validated diagnoses. Models remain transparently marked as unavailable until trained
            and evaluated on verified, patient-split public histopathology datasets.
          </span>
        </div>
      </AlertBox>
    </div>
  );
}
