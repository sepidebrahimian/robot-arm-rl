# R100 — independent final diagnostic qualification

Final scientific checkpoint for the common total-command-aware projection defined and frozen in R99. The R100 bank is distinct from development and was locked in the original R99 protocol archive before any R99 fit, not selected from final scores. The procedure compares identity and the common locked projection for all fixed policies, plus unchanged context controls. No training or threshold tuning here.

The R99 public implementation is in [forward-r99](../forward-r99/README.md). Its public files are reading copies; restore **exact** original owner-authorized private sources and archives for digest verification. No selected parameter, case seeds, fitted parameters, actor weights, raw records or final outcome report are present in public Git.

## Archive-only verification
Reconstruct the original folder layout with sibling directories `r99` and `r100`, original previous studies and frozen actor files. Keep the original raw ZIP filenames. With the pinned CPU environment:
```bash
python r100/verify_archive100.py --r99 r99 --r100 r100
cd r99
python analyze99.py test-audit
python analyze99.py analyze
python plot99.py
```
The first command verifies the local manifests, original dev and test raw part digests, frozen test-bank digest and selection lock. The remaining commands verify and rederive archived metrics and the paired independent analysis without new plant simulation. Refer to the owner's R99 and R100 reports for scientific acceptance gates and conclusions.

Numerical completion is not operational or hardware qualification. The review checkpoint does not automatically launch any further experiment.
