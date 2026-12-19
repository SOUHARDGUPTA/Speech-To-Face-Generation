# Optional MAV-Celeb research adapter

The baseline AST and FaceDecoder architecture and weights remain unchanged. The adapter is inserted between the existing 4096-dimensional AST embedding and the decoder; it adds a bounded residual. The default behavior remains the original model.

The experiment uses Hindi/English audio-image pairs from MAV-Celeb v2. These pairs need not be synchronized; the adapter is domain adaptation, not expression supervision or identification. The research gates measure masked texture/landmark errors and preservation of the original background. They do not demonstrate someone's real identity, ethnicity, emotional state, or facial appearance. Do not use the generated representation to infer these traits. The generated face is synthetic. Observe dataset terms; no dataset images, audio, user files, or checkpoints are committed here.

## Enable (local research only)

1. Obtain the version-5 export `mavceleb_research_adapter.pt` from the associated Colab experiment after its internal evaluation gate passes. Use only the original compatible `ast.pt` and `face_decoder.pt` checkpoints used during the experiment. Copy the three weights to the existing `models/` folder. Both original weights are unchanged.
2. Set `S2F_DOMAIN_ADAPTER_PATH` to the adapter file before starting Flask. On PowerShell:

```powershell
$env:S2F_DOMAIN_ADAPTER_PATH = "models/mavceleb_research_adapter.pt"
python app.py
```

Linux/macOS:

```bash
S2F_DOMAIN_ADAPTER_PATH=models/mavceleb_research_adapter.pt python app.py
```

Leave the variable unset to use the original model. The loader rejects unsupported checkpoints and does not silently substitute the baseline if the configured file is invalid. Reload the app to change the setting. No public deployment or expression capability is claimed.

## Tests

```bash
python -m unittest discover -s tests -p 'test_domain_adapter.py'
```

The unit tests check the zero initialization, residual bound, strict export loading, disabled behavior, and reload equivalence. The Colab notebook performs separate actual-model inference checks. For expression control, use a separately validated emotion-labelled dataset and adapter; do not train emotions from unsynchronized MAV-Celeb pairs.
