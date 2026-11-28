# Source coverage — Lujo Bauer

## Central manuscript

Estimating LLM Consistency: A User Baseline vs Surrogate Metrics, Wu, Lin, Akgul and Bauer, EMNLP 2025, DOI 10.18653/v1/2025.emnlp-main.1554. The selected publisher PDF is 15 pages, 1,133,069 bytes, SHA b75a140c33a73a59d0c57b92edae513ce9aa5290dbf7e48447e47d23152da21c. All 864 physical extracted lines were read through EOF, including references/appendix. All six figures were visually inspected on physical pages 3,7,8,13,14; the DLR equation and aggregation equations were inspected on pages 3/5. Rendered source images remain private. No additional supporting manuscript has yet been selected or claimed as read.

The paper concerns perceived semantic consistency, an independent property from answer correctness. Its response-pair, response-to-set and prompt estimands stay distinct. It reports 2,976 participants, 14,880 comparisons, 100 prompts and 1,000 responses. Those are author reports until any corresponding released-data reanalysis is completed. It does not supply an empirical factual-support label for this proposed project.

## Official pages

The official contact page was fetched live and fully read: https://users.ece.cmu.edu/~lbauer/contact.html. It gives first initial plus last name at cmu.edu, corresponding to lbauer@cmu.edu. Current official S3D/CyLab/ECE search excerpts confirm a CMU professor. The complete 529-line homepage was acquired and inventoried, with its header and selected consistency-paper entry inspected; the rest of its long historical publication list is not claimed as fully read. The selected ACL landing-page paper details and artifact links were inspected; repeated export-format boilerplate was not exhaustively read. The direct contact page contains no recruiting invitation. No opening, submitted application, SOP mention, eligibility or prior relationship is inferred.

## Released artifact

The official homepage/paper links OSF T9BF5, DOI 10.17605/OSF.IO/T9BF5. The full extracted OSF overview and metadata were read. It explicitly says No License. The single artifact.zip is 2,026,853 bytes; exact archive/member hashes and sizes are in the private inventory. The ZIP was safely extracted as data. It contains no pickles or executable binary. No downloaded code or notebook was executed.

The README, complete existing_metrics_for_similarity.py, both full response-generation scripts and all notebook cell source in inter_user_agreements.ipynb were read through EOF. The notebook's stored outputs are not independently validated. Original source remains private, without an assumed redistribution license. The used path of the proposed reanalysis is owned CSV/JSON parsing, not these heavyweight generation/model scripts.

All seven CSVs were consumed by a CSV parser through EOF for schema and row inventory. That is structural coverage, not a claim to have semantically read every participant response. Saved metric and aggregate-rating tables each contain 1,530 Gemma, 1,485 Llama and 1,485 Mistral pair rows. The raw anonymized survey contains 14,841 rows and a pseudonymous Participant_ID column. It remains private, and its 39-row difference from the paper's comparison count is not filled by assumption. Three prompt JSON maps were acquired and their complete ID sets checked against metric tables; original prompt text is not destined for public redistribution.

README advertises models/logits directories, but neither exists in the complete acquired archive. Thus the 16-logit ensemble cannot be exactly reproduced from this artifact. The response-generation scripts also depend on models, CUDA and original dataset fields absent from these prompt maps. No model, provider, semantic encoder, entailment model or original scoring code has run locally.

The generation scripts define CoQA IDs <100 and LMSYS IDs >=100. The released notebook instead partitions <=100 versus >100, which would classify the LMSYS prompt 100 differently. The owned reanalysis will use the actual generation boundary and disclose that difference. The agreement notebook removes all values tied at either extreme and references an undefined survey_results_pivot. That is distinct from equation 1's one-minimum/one-maximum trim; its original alpha is not silently assumed reproduced.

## Prospective extension

FEASIBILITY.md supersedes the archived consistency-versus-factual-support proposal because no factuality labels were acquired. PROTOCOL_DRAFT.md specifies a bounded grouped-prompt calibration/dispersion-weighting study with seven strong controls. No correlations, fitting, held-out outcome analysis or local reproduction has run at this entry. Input preparation and independent checks precede any seal and scored execution. Later evidence must record actual outcomes separately.

The per-file private ledger is analysis/source-coverage.json. Papers, rendered figures, original code/data, participant identifiers, response strings and local QA stay excluded from the public repository and website.

## Pre-score input investigation

Five non-overwriting input-preparation attempts were retained before any released-data fitting. The final source/independent reconstruction passed on all 1,000 responses, 4,500 pairs and 100 numeric prompt groups. AMENDMENTS.md records normalized survey scores, 45 groups below five ratings, actual response IDs up to 29, double-escaped presentation, mixed ID types and the conflicting duplicate Mistral prompt 109. The owned study keeps the conflict visible and does not choose a question text. The raw survey contains 2,938 distinct unordered response-string groups; the paper's 756 figure is a separate author report without a verified reconciliation. No author-code execution or local model inference occurred.

The original first draft is history/PROTOCOL_input_v1.md. Private input-attempt receipts retain errors and timestamps. All seven CSVs are parsed to EOF during each independent source reconstruction; three prompt maps are fully parsed and their complete numeric ID sets checked. Both full generation scripts are now also read through EOF; their source bodies are never executed.
