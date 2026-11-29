# Prediction flagging

Users can report incorrect predictions in both the single-image
and batch prediction interfaces.

## Storage and privacy

Reports are stored locally in CSV files under:

- `.gradio/flagged/single/`
- `.gradio/flagged/batch/`

Each report contains the model name, prediction results,
confidence scores, flag reason and timestamp.

Uploaded images and filenames are not retained in these reports.

## Production limitation

The application runs on Render's free tier, which uses an
ephemeral filesystem. Flagged predictions may be lost when
the service restarts or is redeployed.

Persistent storage would be required to retain feedback
reliably in production. This is outside the current project scope.
