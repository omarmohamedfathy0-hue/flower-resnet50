# Flower deployment evaluation update

On December 31, 2026, all **52 reconstructed held-out test images** were evaluated with the saved AI Studio **MobileNetV3 Small plus multinomial logistic regression baseline**. It scored **46/52 (88.46%)**, with macro F1 **0.8824**. The 95% Wilson interval for accuracy was **77.03%–94.60%**, assuming independent observations. The small test set limits precision.

This result belongs to the deployed baseline. **It does not evaluate the original ResNet-50 experiment.** The trained original five-class checkpoint remains unavailable.

The original baseline split was reconstructed and its source archives and deployed weights checked by SHA-256. The resulting confusion matrix matched the historical baseline report exactly. No exact RGB overlap was found across train, validation and test after applying the historical exact-RGB/identical-dHash deduplication rules. These rules do not prove separation by plant, capture session or image source.

The test set had already been evaluated. This is a reproduction result, and no original ResNet training was completed in this batch.

See [aggregate metrics, split audit and fingerprints](evaluation.json). Images, archive member names and model weights are excluded.
