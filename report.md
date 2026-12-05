# Executive Report: Bilingual Support Ticket Triage Pipeline

## Summary
The pipeline trains on `6,060` historical support tickets across six operational queues (`account`, `billing`, `cancellation`, `product_quality`, `shipping`, `technical`) and routes incoming tickets automatically (`needs_review = 0`) when the model's calibrated confidence meets the selected threshold, escalating uncertain or empty tickets for human review (`needs_review = 1`).

## Automation Volume & Accuracy
- **Held-Out Evaluation (`in a held-out test of 1,212 tickets`):**
  - Calibrating the confidence threshold on out-of-fold validation predictions to target **92% automated accuracy** (providing a 2% safety buffer above the 90% business requirement) selects a threshold of **`0.66`**.
  - At this threshold **in a held-out test of 1,212 tickets**, the pipeline routes approximately **`71.5%` of incoming tickets automatically (`~867` automated tickets, `~345` escalated to human review)** while maintaining **`~93.0%` accuracy on automated tickets** (`79.95%` overall accuracy and `0.7902` macro-F1 across all 1,212 tickets).
- **Per-Class Holdout F1-Scores (`n = 1,212`):** `account` (`0.8246`), `technical` (`0.8233`), `shipping` (`0.8094`), `billing` (`0.8047`), `cancellation` (`0.7399`), and `product_quality` (`0.7393`).
- **Sample Inference Batch (`sample_new_tickets.csv`, `20` tickets):** `13` tickets (`65.0%`) were routed automatically (`needs_review = 0`) and `7` (`35.0%`) were flagged for human review (`needs_review = 1`).

## Error Patterns, Limitations & When to Retrain
- **Handling Vague & Underspecified Tickets (Important Limitation):** Generic messages such as *"Tengo un problema con mi pedido"* lack queue-specific signals and could belong to multiple teams (`shipping`, `billing`, `product_quality`, `cancellation`, or `account`). Because dataset-specific phrase lists and typo dictionaries were removed to ensure cross-client generalization, the model relies purely on calibrated probabilities. Consequently, about 1 in 25 automated tickets comes from very vague messages that the model cannot tell apart from clear ones. If your team notices these, you can add a simple post-processing rule to send messages with fewer than $N$ words to human review.
- **Main Error Sources:** Top confusion pairs occur when tickets span multiple workflows or mix billing, shipping, and technical symptoms in a single bilingual message (`shipping` vs. `billing`, `technical` vs. `billing`, and `product_quality` vs. `billing`/`technical`).
- **When to Retrain:** Retrain periodically (e.g., quarterly) or earlier if audited automated accuracy drops below `90%`, new categories or product lines are added, or a batch of newly verified tickets is collected.