# Models

The model IDs live only in each feature's `feature.yaml`. This page records why the example uses the models it does, so a change to them is a deliberate one.

| Role | Model | Price per 1M tokens (input / output) | Why |
| --- | --- | --- | --- |
| Feature under test | `gpt-6-luna` | $0.10 / $0.50 | OpenAI's cheapest current model, the realistic choice for a high-volume classifier. |
| Judge | `gpt-6-sol` | $2.00 / $10.00 | A larger model than the feature's, so the judge does not favor its own style. evalgate rejects a judge model equal to the feature's model. |

Prices are OpenAI's standard rates, checked on 2026-12-09 at https://developers.openai.com/api/docs/pricing. Batch and Flex cost half. Check the page again before relying on these numbers, for example when setting the run's cost cap.

`gpt-6.2-sol` is a newer Sol model at the same price. Moving the judge to it changes how cases are rated, so do it in its own pull request and let the gate compare the result.
