# Native temporal Main cohort

Packaged as `processed_1.3.0` for iMINDBench 0.2.0 and processed 1.3.0.
The folder names data compatibility; the source revision and manifest hashes
identify the exact cohort snapshot.

These manifests select 315 subject/session/task units and 620 folds from
processed 1.3.0 recordings. Select them with
`experiment=decodable`. Use iMINDBench 0.1.1 for original 1.1.2 recordings.

A unit enters Main when the greater of its mean validation ROC-AUC from
Multi-STFT Logistic and 500 Hz waveform HTNet is strictly greater than 0.60.
Selection uses seed 42 and only original folds with at least 10 examples per
class in each train/validation/test split. Other model results and test scores
do not affect membership. The supplied `subject_sessions` lists are authoritative;
`subject_session_details` records validation scores and the `supported_folds`
that may be scored for those members.

`experiment=default` evaluates every basic-valid fold independently of this
manifest. The benchmark has 585 units and 1,170 evaluable folds. Main contributes 620
folds; the other 550 form Challenge. A Main unit's low-count sibling fold can
therefore belong to Challenge. This is a fold partition, not disjoint unit sets.

Use the same manifests for every model. Each JSON identifies the selector and
partition rules and includes the baseline validation scores used for selection.

Each JSON declares `derived_version: "1.3.0"`; there is no separate split-version field.
The 30/70 cohort replaces the earlier development cohort built with 25/75 cuts.
Membership comes from the completed fixed30_70 screening run; its original
training artifacts remain unchanged. The 1.3.0 export verifies identical waveforms,
selections and scores and rebuilds selection identities and result receipts.
