# Draft validation record

Validation date: **29 November 2026**.

| Check | Observed result |
| --- | --- |
| Offline numerical tests | 11 passed |
| Pipeline output-discovery checks | 2 passed |
| Reported-table validation | Passed; 15 score rows and 18 selected interval rows |
| Python source compilation | Passed |
| Windows PowerShell 5.1 parser | All three repository PowerShell scripts passed |
| New historical market-data rerun | Not performed for this draft |
| GitHub publication | Not performed |
| Hosted GitHub Actions run | Not performed |

The local Python test environment contained NumPy 2.3.5 and pandas 3.0.1. These offline checks passed there; this is not an exact recreation of the original scientific environment. The research requirements retain pandas below 3, consistent with the original launchers, and the configured CI resolves that declared range. Original full-run package lockfiles were not accessible to this packaging session.

The publishing script was syntax checked, not executed against GitHub. The full pipeline runner's individual research stages were not rerun against historical data here. The new orchestration checks verify that output discovery selects the newly created directory and rejects a failed status.

Earlier author-reported market runs and audit PASS outputs are described in the result provenance. They are distinct from this draft validation record. A clean hosted CI run and comparison with original forecast/manifest exports remain useful before treating this as a verified historical release.
