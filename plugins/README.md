# plugins/

Reserved for SuperClaude Framework plugin extensions for this project (e.g.
a real case-intake data source, alternative model backends, or
output-sink plugins for the triage report).

No plugins are defined yet. triage-sklearn currently trains and scores
against `scripts/generate_fixtures.py`-generated synthetic data
(`fixtures/dossier.txt`, `fixtures/train.csv`, `fixtures/test.csv`) — see
`PLANNING.md` for the exact data flow through `dossier_parser` →
`model_pipeline` → `report_generator`. The intended extension point is
replacing that synthetic fixture generator with a real case-intake source
(or an alternate adjudication-dossier format implementing the same
`DossierRules` contract), each installable as a plugin under this
directory.
