# Writing the QuantHedge report

Apply this guide when drafting or revising report prose, including the executive summary and appendices.

## Plan each paragraph before drafting it

Write two planning paragraphs in private drafting notes before writing each report paragraph. Keep the notes out of the rendered PDF. When revising an existing paragraph, use the same exercise to decide which material to keep.

1. **The paragraph's job in the report.** Name the question the reader brings to this point. Identify what the preceding argument has established and what the reader must understand before moving on. Finish the note by stating the one claim this paragraph earns its place by making.
2. **The flow of the argument.** Sketch the reasoning in the order the reader needs it. Give the proposed topic sentence, identify the comparison or evidence that supports it, and explain the inference the evidence permits. Identify any assumption that could change the inference and decide where the paragraph should land.

## Build a paragraph around one claim

Every paragraph of report prose must contain **at least six complete sentences**. Open with a topic sentence specific enough for a reader to anticipate the argument. Give the reader the context needed to assess the claim, then introduce the evidence and explain how it supports the inference. Use each additional sentence to answer a question the preceding sentence leaves open. End when the reader understands what follows from the evidence. If the idea needs fewer than six sentences, fold it into a related paragraph or cut it. A heading, display equation, or citation cannot supply a missing sentence.

## Make tables and figures part of the argument

- **Give each exhibit a reason to exist.** Use a table when the reader needs to look up exact quantities or compare like quantities across rows. Use a figure when the reader needs to see a pattern, such as how a hedge behaves as the underlying approaches the barrier.
- **Refer to every table and figure in the body text**, including appendix exhibits in the relevant appendix prose. Put a unique LaTeX label immediately after each caption and use a nonbreaking space before the reference, as in `Table~\ref{tab:forward-results}` or `Figure~\ref{fig:hedge-near-barrier}`. Introduce the exhibit where its evidence first matters. Name the comparison or feature the reader should inspect. Avoid manually numbered references and references that depend on page position.
- **Let the table carry its numbers.** In prose, identify the pattern, reversal, trade-off, or decision the entries establish. Repeat a table value only when that particular number matters in its own right, and say why it matters. A premium shortfall that determines whether the quoted price covers the hedge can justify an exact dollar amount. A ranking that the reader can verify in the table rarely needs a recital of premiums.
- **Make the exhibit readable on its own.** Identify the quantity, units, population or time window, and comparison in the caption, headers, or axis labels. Explain interval bars, abbreviations, and sign conventions where readers encounter them. Keep fund order, strategy names, and units consistent across related exhibits so readers can compare them directly.

## Give each section a distinct purpose

- **Executive summary.** Lead with the pricing or hedging decision the report supports. Identify the evidence that most affects that decision and the condition most likely to change it. A reader who stops here should know which action the authors favor and why.
- **Methods.** Define the contract, objective, baseline, and evaluation procedure before reporting performance. State which information was available when a hedge was chosen, how strategies were selected, and which paths or dates were used to evaluate them. Give enough detail for another analyst to reproduce a comparison. Move lengthy calibration inputs to a referenced appendix.
- **Results.** Organize paragraphs around questions a reader would ask of the evidence. For each comparison, identify the strategies, evaluation setting, and outcome that favors one strategy. Distinguish findings from forward simulation and historical backtesting, especially when their rankings differ.
- **Discussion.** Explain which findings drive the recommendation, where they apply, and which assumptions could reverse it. If lower fees come at the cost of greater tail exposure, connect that trade-off to the stated hedging objective. Give limitations a consequence the reader can use.

## Write claims that a reader can check

- **Name the basis of comparison.** Replace “the hedge performed better” with the metric, baseline, and setting. For example, if supported, write “On matched opening dates, the rollout hedge required a lower premium than the cash hedge.” A comparison needs a common unit and a consistent basis, such as dollars per contract or dollars for the entire book.
- **Match certainty to the evidence.** Distinguish an observed difference from an explanation for it. If a paired interval includes zero, explain that the comparison leaves the direction of the difference uncertain. Attribute a change to fees or risk only when the decomposition supports that explanation.
- **Define notation where it does work.** Introduce each symbol at first use, give its units, and explain the meaning of its sign when the sign affects the conclusion. After a displayed equation, interpret the relationship the reader will use. Keep the same term and symbol for the same quantity throughout the report.
- **Keep evidence traceable.** Cite the source of an external fact or modeling assumption where it enters the argument. Connect an empirical claim to its figure, table, or derivation. Identify whether a conclusion applies to a single fund, a particular calibration window, or the combined book.
- **Make sentences easy to follow.** Put the actor or quantity near its verb. Prefer “the model estimates the premium” to “an estimation of the premium is performed.” Carry a familiar term from one sentence into the next before adding new information. Replace vague pointers such as “this shows” with the result or comparison they refer to.

## Revise in reading order

1. Read only the topic sentences, in order. Check that they form a coherent argument from the contract question to the recommendation. Move, merge, or cut paragraphs that repeat a claim or assume a result the reader has yet to see.
2. Read each paragraph against its two planning notes. Check that it develops one claim in at least six complete sentences and that each sentence advances the reasoning. Remove repeated table entries and explain the significance of any exceptional number retained.
3. Compile the report and read the PDF. Check that every figure and table has a meaningful in-text reference, every reference resolves to its intended exhibit, and the units and sign conventions agree across prose, equations, and captions.
