# Native temporal Main cohort

Packaged as `stft_or_htnet_500hz_val_mean0p60_v0.2.0` for iMINDBench 0.2.0 and processed 1.2.0.

These manifests select 313 subject/session/task units and 616 folds from
processed 1.2.0 (`shared-temporal-v1`) recordings. Select them with
`experiment=decodable`. Use iMINDBench 0.1.1 for original 1.1.2 recordings.

A unit enters Main when the greater of its mean validation ROC-AUC from
Multi-STFT Logistic and 500 Hz waveform HTNet is strictly greater than 0.60.
Selection uses seed 42 and only original folds with at least 10 examples per
class in each train/validation/test split. Other model results and test scores
do not affect membership. The supplied `subject_sessions` lists are authoritative;
`subject_session_details` records validation scores and the `supported_folds`
that may be scored for those members.

`experiment=default` evaluates every basic-valid fold independently of this
manifest. The benchmark has 585 units and 1,165 evaluable folds; five
additional candidate folds have empty validation splits. Main contributes 616
folds; the other 549 form Challenge. A Main unit's low-count sibling fold can
therefore belong to Challenge. This is a fold partition, not disjoint unit sets.

Use the same manifests for every model. Each JSON identifies the selector and
partition rules and includes the baseline validation scores used for selection.
