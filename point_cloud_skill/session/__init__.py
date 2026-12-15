"""The pcs session layer: sessions in the runs folder, rebuilt on every call.

- :mod:`.api`: the commands (start, act, show, end, gif, sessions, check, questions, scenes);
- :mod:`.runs`: the runs folder (``./.pcs_runs`` or ``$PCS_RUNS_DIR``) and its marker;
- :mod:`.record`: one session folder (session.json, state.json, calls.jsonl, observations, files);
- :mod:`.rebuild`: re-executing the logged calls in a fresh engine, committing the new observation;
- :mod:`.storage`: the ``storage.*`` hook (replay and live modes);
- :mod:`.output`: format B (stdout) and the observation files;
- :mod:`.factory`: the engine configuration; :mod:`.errors`: exit codes.
"""
