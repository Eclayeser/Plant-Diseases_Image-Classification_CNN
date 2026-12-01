# AI use statement

We used Claude, Claude Code, ChatGPT, Codex and CodeRabbit while developing our plant disease classifier. The type of assistance varied by task. We used AI to help us understand PyTorch and Gradio, review code, debug training and deployment, write tests, and draft documentation from our experiment results. We recorded how we used each tool and estimated how much of the resulting code or text it generated in `AI_USE.md`.

## Where we used AI most

We compared our estimates for test code, experiment write-ups and the user interface. Of those three areas, we attributed the largest share to AI when we wrote tests. In some cases, we chose what to test, used AI to write the test code, then ran the tests and checked the results ourselves.

| Area | Number of estimates | Average share we attributed to AI |
|---|---:|---:|
| Test code in entries covering tests only | 24 | 63% |
| Experiment write-ups | 15 | 48% |
| UI code in entries covering only `app/app.py` | 4 | 24% |

We gave each estimate equal weight and counted the repeated SGP-12 test entry once. We used these averages to compare the work described in those entries. We recorded percentages for individual tasks but did not track the number of lines or hours behind each estimate.

## How we checked AI-assisted work

When we built our first CNN, we used Claude to understand how to connect the convolutional blocks. We chose the layer sizes and wrote the loop that connected them. For our first Gradio interface, we followed the Week 6 notebook and the Gradio documentation, then used Claude to review our code. We tested the interface locally with our trained models.

We also checked the tests that AI wrote. For example, Claude wrote tests for our evaluation of how the classifier handled changes to an image. When the blur test failed, we checked the test image and corrected its size.

For the final production runs, we used Claude to help plan how we would select the models. We agreed on the selection rule before the runs, wrote the configurations, ran training and evaluation, and chose which models to publish. Claude used the saved results to help draft the write-up, which we reviewed and edited. For our regularisation comparison, we ran the experiments and exported the results from ClearML, then used Codex to help us interpret the results and structure the report.
