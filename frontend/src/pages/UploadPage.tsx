import React, { useRef, useState } from 'react';
import { ArrowRight, CheckCircle2, FileImage, Trash2, UploadCloud } from 'lucide-react';
import { AlertBox, Badge, Button, Card, PageHeader } from '@/components/ui';
import { uploadImages } from '@/services/api';
import type { PageId, UploadResponse } from '@/types/api';

const ACCEPTED_EXTS = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.svs', '.ndpi', '.mrxs', '.scn', '.bif'];

function validateFile(file: File): string | null {
  const name = file.name.toLowerCase();
  if (!ACCEPTED_EXTS.some((ext) => name.endsWith(ext))) {
    return `Unsupported file type. Allowed: ${ACCEPTED_EXTS.join(', ')}`;
  }
  if (file.size > 150 * 1024 * 1024) {
    return 'File exceeds maximum 150 MB upload limit.';
  }
  return null;
}

interface DropZoneProps {
  title: string;
  subtitle: string;
  accent: 'navy' | 'teal';
  file: File | null;
  preview: string | null;
  dimensions: string | null;
  onSelect: (file: File) => void;
  onClear: () => void;
}

function DropZone({ title, subtitle, accent, file, preview, dimensions, onSelect, onClear }: DropZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onSelect(f);
  };

  return (
    <Card
      className={`space-y-4 border-2 border-dashed transition ${
        dragging
          ? 'border-teal bg-teal/5'
          : accent === 'teal'
          ? 'border-teal/40 hover:border-teal'
          : 'border-navy/30 hover:border-navy'
      }`}
    >
      <div className="flex items-start justify-between">
        <div>
          <Badge variant={accent === 'teal' ? 'teal' : 'navy'}>{title}</Badge>
          <p className="mt-1.5 text-xs text-muted-foreground">{subtitle}</p>
        </div>
        {file && (
          <button
            type="button"
            onClick={onClear}
            className="rounded-lg p-1.5 text-muted-foreground hover:bg-red-50 hover:text-red-600"
            title="Remove image"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        )}
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className="flex min-h-[200px] cursor-pointer flex-col items-center justify-center rounded-xl bg-muted/40 p-4 text-center hover:bg-muted/70"
      >
        <input
          ref={inputRef}
          type="file"
          className="hidden"
          accept={ACCEPTED_EXTS.join(',')}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onSelect(f);
            e.target.value = '';
          }}
        />
        {preview ? (
          <img
            src={preview}
            alt={`${title} preview`}
            className="max-h-52 rounded-lg border border-border object-contain shadow-sm"
          />
        ) : file ? (
          <div className="space-y-1">
            <FileImage className="mx-auto h-10 w-10 text-teal" />
            <p className="text-xs font-medium">{file.name}</p>
            <p className="text-[11px] text-muted-foreground">Preview unavailable for WSI/TIFF in browser</p>
          </div>
        ) : (
          <div className="space-y-2">
            <UploadCloud className="mx-auto h-10 w-10 text-muted-foreground" />
            <p className="text-xs font-medium">Drag &amp; drop or click to select</p>
            <p className="text-[11px] text-muted-foreground">PNG, JPG, TIFF, SVS, NDPI, MRXS (max 150 MB)</p>
          </div>
        )}
      </div>

      {file && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-muted/50 px-3 py-2 text-[11px]">
          <span className="truncate font-medium">{file.name}</span>
          <span className="text-muted-foreground">
            {(file.size / 1024).toFixed(1)} KB {dimensions ? `• ${dimensions}` : ''}
          </span>
        </div>
      )}
    </Card>
  );
}

export function UploadPage({
  onUploaded,
  onNavigate,
}: {
  onUploaded: (analysisId: string) => void;
  onNavigate: (page: PageId) => void;
}) {
  const [heFile, setHeFile] = useState<File | null>(null);
  const [ihcFile, setIhcFile] = useState<File | null>(null);
  const [hePreview, setHePreview] = useState<string | null>(null);
  const [ihcPreview, setIhcPreview] = useState<string | null>(null);
  const [heDims, setHeDims] = useState<string | null>(null);
  const [ihcDims, setIhcDims] = useState<string | null>(null);

  const [sampleId, setSampleId] = useState('');
  const [patientId, setPatientId] = useState('');
  const [cancerType, setCancerType] = useState('Breast Cancer (Configurable)');

  const [progress, setProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<UploadResponse | null>(null);

  const handleSelect = (modality: 'HE' | 'IHC', file: File) => {
    setError(null);
    const err = validateFile(file);
    if (err) {
      setError(`${modality}: ${err}`);
      return;
    }

    const canPreview = file.type.startsWith('image/') && !file.name.toLowerCase().endsWith('.tif') && !file.name.toLowerCase().endsWith('.tiff');
    const url = canPreview ? URL.createObjectURL(file) : null;

    if (url) {
      const img = new Image();
      img.onload = () => {
        const d = `${img.naturalWidth} × ${img.naturalHeight} px`;
        if (modality === 'HE') setHeDims(d);
        else setIhcDims(d);
      };
      img.src = url;
    }

    if (modality === 'HE') {
      if (hePreview) URL.revokeObjectURL(hePreview);
      setHeFile(file);
      setHePreview(url);
      if (!url) setHeDims(null);
    } else {
      if (ihcPreview) URL.revokeObjectURL(ihcPreview);
      setIhcFile(file);
      setIhcPreview(url);
      if (!url) setIhcDims(null);
    }
  };

  const handleSubmit = async () => {
    if (!heFile && !ihcFile) {
      setError('Please select at least one image (H&E or IHC) before uploading.');
      return;
    }
    setUploading(true);
    setError(null);
    setProgress(0);
    try {
      const res = await uploadImages(
        {
          heFile,
          ihcFile,
          sampleId: sampleId.trim() || undefined,
          patientId: patientId.trim() || undefined,
          cancerType,
        },
        setProgress
      );
      setResult(res);
      onUploaded(res.analysis_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Step 1 of 4"
        title="Upload Histopathology Images"
        description="Upload an H&E slide and its corresponding paired IHC slide for multimodal fusion. H&E-only uploads are also supported for baseline inspection."
      />

      <Card className="grid gap-4 md:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium text-muted-foreground">Sample / Slide ID (optional)</span>
          <input
            type="text"
            value={sampleId}
            onChange={(e) => setSampleId(e.target.value)}
            placeholder="e.g., BRCA_CASE_014"
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs focus:border-teal focus:outline-none"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium text-muted-foreground">Patient ID (optional, prevents leakage)</span>
          <input
            type="text"
            value={patientId}
            onChange={(e) => setPatientId(e.target.value)}
            placeholder="e.g., PAT_0042"
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs focus:border-teal focus:outline-none"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium text-muted-foreground">Cancer Cohort / Type</span>
          <select
            value={cancerType}
            onChange={(e) => setCancerType(e.target.value)}
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs focus:border-teal focus:outline-none"
          >
            <option>Breast Cancer (Configurable)</option>
            <option>NSCLC — PD-L1 Cohort (IGNITE)</option>
            <option>Other / Custom Dataset</option>
          </select>
        </label>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        <DropZone
          title="H&E Modality"
          subtitle="Hematoxylin and Eosin morphological stain"
          accent="navy"
          file={heFile}
          preview={hePreview}
          dimensions={heDims}
          onSelect={(f) => handleSelect('HE', f)}
          onClear={() => {
            if (hePreview) URL.revokeObjectURL(hePreview);
            setHeFile(null);
            setHePreview(null);
            setHeDims(null);
          }}
        />
        <DropZone
          title="IHC Modality"
          subtitle="Immunohistochemistry stain (e.g., HER2, Ki-67, PD-L1)"
          accent="teal"
          file={ihcFile}
          preview={ihcPreview}
          dimensions={ihcDims}
          onSelect={(f) => handleSelect('IHC', f)}
          onClear={() => {
            if (ihcPreview) URL.revokeObjectURL(ihcPreview);
            setIhcFile(null);
            setIhcPreview(null);
            setIhcDims(null);
          }}
        />
      </div>

      {uploading && (
        <Card className="space-y-2">
          <div className="flex justify-between text-xs font-medium">
            <span>Uploading images to backend...</span>
            <span>{progress}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-teal transition-all" style={{ width: `${progress}%` }} />
          </div>
        </Card>
      )}

      {error && <AlertBox tone="red" title="Upload Error">{error}</AlertBox>}

      {result && (
        <AlertBox tone="teal" title="Images Uploaded Successfully">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-1">
              <p className="flex items-center gap-1.5 font-medium">
                <CheckCircle2 className="h-4 w-4" /> Analysis ID: <code className="font-mono">{result.analysis_id}</code> ({result.modality_mode})
              </p>
              {result.warnings.map((w) => (
                <p key={w} className="text-[11px] opacity-90">Note: {w}</p>
              ))}
            </div>
            <Button variant="secondary" size="sm" onClick={() => onNavigate('preprocess')}>
              Continue to Preprocessing <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </AlertBox>
      )}

      <div className="flex justify-end gap-3">
        <Button size="lg" onClick={() => void handleSubmit()} disabled={uploading || (!heFile && !ihcFile)}>
          {uploading ? 'Uploading...' : 'Upload & Create Analysis Case'}
        </Button>
      </div>
    </div>
  );
}
