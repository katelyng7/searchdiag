# Hand check of 30 random title labels

The 30 rows that `ft_data.py` printed on its final run (seed 0), on the data the experiment used. Read by the builder (Claude), not by a clinician.

**Result: 25 right, 4 doubtful, 1 wrong.**

| # | Article title (first 105 characters) | Label (MONDO) | Reading |
|---|---|---|---|
| 1 | Crescentic glomerulonephritis in a patient with advanced lung cancer during erlotinib therapy | MONDO:0001645 crescentic glomerulonephritis | right |
| 2 | Papillary fibroelastoma of the aortic valve presenting with chronic angina and acute stroke: a case repor | MONDO:0005098 stroke disorder | wrong: the diagnosis is the fibroelastoma; stroke is how it presented |
| 3 | Report of Massive Bleed after Chest-drain Insertion in a Case of Job's (hyper-IgE) Syndrome | MONDO:0018037 hyper-IgE syndrome | right |
| 4 | Myeloid sarcoma of the periprostatic tissue and prostate: Case report and review of literature | MONDO:0006861 myeloid sarcoma | right |
| 5 | Q Fever Presented as a Large Retroperitoneal Pseudotumoral Mass | MONDO:0019186 Q fever | right |
| 6 | Chronic Mycobacterium avium skin and soft tissue infection complicated with scalp osteomyelitis possibly | MONDO:0005246 osteomyelitis | doubtful: osteomyelitis is a complication of the infection in the title |
| 7 | A complex variant t(3;15) (q26;q13) representing cryptic/masked acute promyelocytic leukaemia with a nove | MONDO:0012883 acute promyelocytic leukemia | right |
| 8 | Left Side Appendicitis with Midgut Malrotation in an Adult | MONDO:0005649 appendicitis | right |
| 9 | Protein Loosing Enteropathy Secondary to Strongyloidiasis: Case Report and Review of the Literature | MONDO:0005974 strongyloidiasis | right |
| 10 | A Case of Ultrasound Diagnosis of Fetal Hiatal Hernia in Late Third Trimester of Pregnancy | MONDO:0007721 hiatus hernia | right |
| 11 | Lumbar Spinal Candida Glabrata Treated Without Surgical Intervention: A Case Report | MONDO:0022636 candida glabrata infection | right |
| 12 | Status epilepticus as the only presentation of the neonatal Bartter syndrome | MONDO:0015231 Bartter syndrome | right |
| 13 | Successful treatment of Sezary syndrome with extracorporeal photopheresis – The first attempt in India | MONDO:0017844 Sezary syndrome | right |
| 14 | Myxopapillary Ependymoma of the Cauda Equina in a 5-Year-Old Boy | MONDO:0016699 myxopapillary ependymoma | right |
| 15 | A Rare Case of Pneumocystis Pneumonia in HIV Patient on Glucocorticoid | MONDO:0019121 pneumocystosis | right |
| 16 | Verruciform xanthoma of the palatal gingiva: a report of two cases | MONDO:0003640 verruciform xanthoma of skin | right |
| 17 | Glomangioma of the trachea: A case report and literature review | MONDO:0002299 glomangioma | right |
| 18 | Endoscopic ultrasonography for pre-operative local assessment and endoscopic ultrasonography-guided marki | MONDO:0002688 duodenal obstruction | doubtful: the title is about a procedure; cut off at 105 characters |
| 19 | Hidradenoma Papilliferum: Everyone Else's Diagnosis | MONDO:0003446 papillary hidradenoma | right |
| 20 | A case of optic-nerve hypoplasia and anterior segment abnormality associated with facial cleft | MONDO:0015411 facial cleft | doubtful: facial cleft is the associated condition, not the main finding |
| 21 | Segmental duodenectomy with duodenojejunostomy of gastrointestinal stromal tumor involving the duodenum | MONDO:0011719 gastrointestinal stromal tumor | right |
| 22 | Images of Cecal Volvulus From a Strangulating Fallopian Tube: A Case Report | MONDO:0004570 intestinal volvulus | right |
| 23 | Amyand's Hernia with Appendicitis: A Case Report and Integrative Review | MONDO:0005649 appendicitis | right |
| 24 | Small Cell Variant of Medullary Thyroid Carcinoma: A Possible Treatment | MONDO:0015277 medullary thyroid gland carcinoma | right |
| 25 | Hypersensitivity Pneumonitis From Fire-Retardant Spray in a Patient With Multiple Lung Pathologies and El | MONDO:0017853 hypersensitivity pneumonitis | right |
| 26 | Spontaneous Hemoperitoneum From a Ruptured Gastrointestinal Stromal Tumor | MONDO:0011719 gastrointestinal stromal tumor | right |
| 27 | Incidental Collision Tumor of Hepatocellular Carcinoma and Neuroendocrine Carcinoma | MONDO:0007256 hepatocellular carcinoma | doubtful: a collision of two tumors; only one is labeled |
| 28 | Nesidioblastosis and Insulinoma: A Rare Coexistence and a Therapeutic Challenge | MONDO:0024677 pancreatic insulinoma | right |
| 29 | Two Cases of Wells Syndrome with Marked Swelling in the Hands | MONDO:0019547 Wells syndrome | right |
| 30 | Pulmonary alveolar microlithiasis: A rare disease treated with lung transplantation, first case from Indi | MONDO:0009928 pulmonary alveolar microlithiasis | right |
