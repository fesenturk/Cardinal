"""The user-visible default style for the Cardinal Open WebUI connection."""

INSTRUCTION = "Answer the user's request directly. Keep your reply concise, follow the requested format and length, and stop when the request is complete."


def chat_messages(messages, *, profile="concise"):
    if profile == "bare" or any(
        m.get("role") in ("system", "developer") for m in messages
    ):
        return messages
    return [{"role": "system", "content": INSTRUCTION}, *messages]
