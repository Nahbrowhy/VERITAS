# Dataset license and access audit

Audit date: 2026-11-09. Sources below are the official dataset pages or repositories, not mirrors. This audit inspected metadata and documentation only; no dataset images or videos were downloaded.

## DeepGuard

- Official page: <https://huggingface.co/datasets/Sowaiba01/Deepfake>
- Pinned repository revision inspected: `d8b189507fc026b3e0c794a06c318cb13d0c8743`.
- The Hugging Face card declares the MIT license, public access, and no sign-in requirement.
- The card claims 5,426 fake and 5,426 real JPEG images. The pinned `metadata.csv` contains 5,352 pair rows, 74 fewer than the card's claimed per-class count. The discrepancy is unresolved; sampling must be restricted to the verified metadata pairs. It says fakes were made with InsightFace `inswapper_128`.
- The repository metadata file declares columns `id`, `fake_file`, `real_file`, `method`, `source_identity`, `target_face`, `label_fake`, and `label_real`. Inspected rows map fake to `1` and real to `0`. The dataset viewer cannot infer a split from the folder-based repository; the card's counts and metadata are the available schema documentation.
- The complete pinned repository file listing reports 5,426 JPEGs in each class, totaling 283,631,670 bytes (270.49 MiB). This is an exact sum of official file-size metadata, not an estimate; downloads are checked against each file's size and LFS SHA-256 digest.
- The card does not provide an independently verifiable source-image corpus, individual image rights/consent records, or evidence that the generator model's terms transfer to dataset consumers. The declared MIT license is recorded as-is, but does not independently establish those upstream facts. Keep any research sample local and do not redistribute it.

## Hemg: deepfake-and-real-images

- Official page: <https://huggingface.co/datasets/Hemg/deepfake-and-real-images>
- The dataset is public and ungated. Its README has no license declaration and no research-use terms were found in the repository metadata. Public download availability is not evidence of permission to reuse copyrighted images. **Do not download or use it until the owner provides a license or written permission covering academic research.**
- The card declares one `train` split with 190,335 rows, an image column and a class-label column. Images are 256 by 256 pixels. Labels are `0=Fake` and `1=Real`. Dataset-server statistics report 95,134 Fake and 95,201 Real examples.
- Five Parquet files total 1,793,526,801 bytes (about 1.67 GiB); the reported decoded dataset size is 2,075,580,719 bytes. The entire dataset is not needed for a small sample. The card does not describe the source corpus, manipulation methods, or identity/video grouping.
- The dataset rows appear class-ordered in inspected examples; no random-split assumption should be made. If rights are cleared, sample through the official dataset service and preserve row IDs and class labels, then audit duplicates before defining evaluation splits.

## Other candidates named in the project brief

- **FaceForensics++**: <https://github.com/ondyari/FaceForensics>. The official repository says access requires submitting an application and receiving the download script. Data use is governed by the FaceForensics Terms of Use; the repository's MIT code license is not the dataset license. Do not fetch through mirrors or public benchmark endpoints as a substitute for authorization.
- **Celeb-DF v2**: <https://github.com/yuezunli/celeb-deepfakeforensics>. The official repository requires an access request and acceptance, and publishes dataset terms/privacy statements. The videos originate from YouTube; no general redistribution permission is implied.
- **WildDeepfake**: <https://github.com/xingjunm/wild-deepfake>. The official repository describes 7,314 face sequences from 707 fake videos and requires a signed research-use agreement and applicant verification. Do not use the linked public mirror to bypass that agreement.
- **YouTube-DF**: The project brief gives no URL, paper, or maintainer. The exact name did not identify one unambiguous canonical source in this audit. No license, data schema, or access terms are asserted; provide the intended official reference before considering it.

## Current sampling decision

The requested collection is the complete DeepGuard image tree: 5,426 real and 5,426 fake JPEGs (270.49 MiB), below the 20 GB storage ceiling. It was downloaded from the pinned revision and all file sizes, LFS SHA-256 digests, and JPEG decoding were verified. The pinned `metadata.csv` contains 5,352 pairs, leaving 74 images per class without pair metadata. Those images are retained with their folder-derived class labels and explicitly marked as unpaired; they must not be used to infer source relationships.

The local audit found 53 pairs of byte-identical REAL images (106 files), with no cross-class duplicate groups and no corrupt images. When creating train/validation/test splits, keep pairs containing identical real images in the same split to prevent exact-image leakage. The local inventory is recorded in `deepguard_local_audit.json`.

Hemg is not included in the download plan because its license/permission is unresolved. If that is resolved, use it only as a separate dataset for independent cross-dataset evaluation; do not merge it into DeepGuard training or represent a random within-dataset split as cross-dataset evaluation.
