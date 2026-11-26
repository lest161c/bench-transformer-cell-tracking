The current presentation needs a rework. The visual layout is EXCELLENT. Perfect positioning, content per slide etc. This should STAY. I do not want to lose this version so work on a new branch.

The biggest issue with the current presentation is the lack of hierarchy and narrative. 
We need to clearly divide the research into the feature ablations / SSL second part and the attention sparse performance analysis as the first part. We need to motivate both. 
The sparse attn is PRIMARELY driven to prevent OOM at HIGH N but can also lead to speedups. There ARE TRADEOFFS which need to be presented clearly by method of comparison. Ideally use the graphs for that. The current version does not use the latest inference and module share experiments AT ALL. 

Then for the feature ablation ssl part the feature ablations are FAR more important as we spend more time there, however we cannot just skip the SSL so we have to present what we did and why it did not work without coming to conclusions that are not in the report.



Here are things to rework per slide:

- update title to new one from report
-S2:misses pos enc mention
"cost and mem" phrasing is weird
S3: weird -> very low level already!
- > still introduction. be more high level!
S4: not reaching FA with mask IS EXPECTED and outlined in the proposal!
-"attention ratio" was also obvious and expected for training
-warp collapsing is still OPEN WORK and not a definitive "not expected"
- "beats learned features" only in probing NOT in injection experiments
- "what did mask cost is only a subquestion -> What is the most efficient attention arch? is main question
S6: removce bottom line comments
- Apart from the kernel-dispatch discussion which should come later we need to first introduce the attn archs we tested
S8: Remove table
S9: Remove comment
S10: This is interesting and should be presented together with S5
S11: Is wrong; for training ad vanvliet scale best, BUT, with amdahls only tiny diff BUT for inference on large N HIGH diff for MEM and fw-time
S13: to much. Remove it (or move to extras)
S14: remove verdict column -> add some detail from reference (cite) -> explain approach "shortly" or the motivation behind this -> mention the new rerun on large N
S15: remove knn_neighbours = -1 remark - show amdahls curves from report instead
S16: Should appear after S9
S17: "labels for free" phrasing is bad -> "Can we pretrain association-head using data augmented pairs" -> or similar
S18: it is another augmentation but its USED differently
The presentation of the data augmentation and SSL experiments should be BRIEF as we left this work tree OPEN

- "what we did instead" is bad phrasing -> rather present as a different part of assignment "feature ablations"
S21: is part of Appendix NOT important
S22: more detail! Remove the bottom text -> maybe two slides here for more detail
S23: just confusing -> needs better clearer presentation

Before we get started with the actual rework I need to to design a "narrative" for the presentation. Make sure it still fits the "expert talk" paradigm and does not spend the time on explaining the basic architecture of trackastra etc. I am speaking to trackastra authors
