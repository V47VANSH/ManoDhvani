import pywhatkit
import datetime
import time

def send_whatsapp_bulk(numbers, message):
    """
    Send a WhatsApp message to multiple numbers 10 seconds apart using pywhatkit.

    :param numbers: List of phone numbers in international format (e.g., +91XXXXXXXXXX)
    :param message: The message string to send
    """
    now = datetime.datetime.now()
    hour = now.hour
    minute = now.minute + 1  # Start from next minute

    for i, number in enumerate(numbers):
        try:
            # schedule each msg i minutes after the first, with hour rollover
            offset = minute + i
            send_min = offset % 60
            send_hr  = (hour + offset // 60) % 24
            pywhatkit.sendwhatmsg(
                phone_no=number,
                message=message,
                time_hour=send_hr,
                time_min=send_min,
                wait_time=10  # Wait time in seconds before sending message
            )
            print(f"Scheduled message to {number} at {send_hr}:{send_min:02d}")
            time.sleep(15)  # Sleep to give time for browser to send and queue
        except Exception as e:
            print(f"Failed to send to {number}: {e}")

if __name__ == "__main__":
    # Example usage
    phone_numbers = ["+919872323945", "+9872323945"]  # Replace with actual numbers
    message_text = "Hello! This is a test message sent via pywhatkit."
    
    send_whatsapp_bulk(phone_numbers, message_text)