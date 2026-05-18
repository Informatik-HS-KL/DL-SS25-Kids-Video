import re

from django import forms


TOPIC_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


class StartJobForm(forms.Form):
    topics = forms.CharField(
        label="Topics",
        help_text="Space-separated topics, e.g. fruits animals",
        max_length=300,
    )

    def clean_topics(self):
        raw = self.cleaned_data["topics"].strip()
        topics = [token for token in raw.split() if token]
        if not topics:
            raise forms.ValidationError("Enter at least one topic.")
        invalid = [token for token in topics if not TOPIC_PATTERN.match(token)]
        if invalid:
            raise forms.ValidationError(
                f"Invalid topic names: {', '.join(invalid)}. Use letters, numbers, _ or - only."
            )
        return topics
