Réseaux de la Multicam A7S en ONNX float32 pour le calcul dans le navigateur (lucky_onnx.js, stackdn_onnx.js),
les mêmes que les NBG de opt/minicam/npu/ (voir npu/README.txt), exportés par
npu/allsky/export_luckydn.py et export_stackdn.py du dépôt A7S.
Lucky Stack (entrée 1×3×512×512, empilement fond retiré ramené à 0–16) :
- luckydn.onnx : débruitage v1 (luckydn_v1).
- luckysharp.onnx : netteté apprise v3 (luckysharp_v3).
- luckysharp_gen.onnx : détails inventés v5 (luckysharp_v5).
Vérifiés le 28/10/2026 contre minicam/luckydn.py (npu/browser/lucky_ref.py + lucky.html) : corrélation 1,000000.
Live Stack (entrée 1×4×544×960, plans R G1 G2 B en σ du bruit, compressés 4·asinh(x/4)) :
- stackdn.onnx : débruitage de l'empilement affiché v2 (stackdn_v2) ; vérifié le 28/10/2026 contre
  minicam/stackdn.py (npu/browser/stackdn_ref.py + stackdn.html) : corrélation 1,000000.
- starnet.onnx : retrait des étoiles v7 (starnet_v7), même entrée ; vérifié le 28/10/2026 avec le nettoyage
  des résidus (web/residue.js) contre la route /npu/stackdn de l'A7S (npu/browser/starless_ref.py +
  starless.html) : corrélation 1,000000, mêmes nombres d'étoiles et de pixels chauds.
- gradnet.onnx : retrait du gradient v1 (copie de opt/minicam/npu/gradnet.onnx de l'A7S ; entrée 1×4×144×256,
  image réduite en unités du ciel compressées 0,05·asinh(x/0,05)) ; vérifié le 28/10/2026 contre
  minicam/gradient.py (npu/browser/gradient_ref.py + gradient.html) : corrélation 1,000000.
