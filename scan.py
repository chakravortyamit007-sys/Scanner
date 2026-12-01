
def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("ERROR: Telegram secrets missing!")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    for i in range(0, len(text), 3800):
        response = requests.post(
            url,
            data={
                "chat_id": chat_id,
                "text": text[i:i + 3800]
            },
            timeout=30
        )

        print("Telegram status:", response.status_code)
        print("Telegram response:", response.text)

        response.raise_for_status()

        if not response.json().get("ok"):
            raise RuntimeError("Telegram rejected the message")
    
    print("Telegram alert sent successfully!")
