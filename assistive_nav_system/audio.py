
import pyttsx3
import threading
import queue
import time

class VoiceAnnouncer:
    def __init__(self, cooldown=3.0):
        """
        Initialize the voice announcer.
        :param cooldown: Time in seconds before repeating the same message.
        """
        self.message_queue = queue.Queue()
        self.last_said = {}
        self.cooldown_time = cooldown
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        """
        Worker loop running in a separate thread.
        Initializes the pyttsx3 engine locally to avoid threading issues.
        """
        try:
            engine = pyttsx3.init()
            # Optional: Configure voice properties here (rate, volume)
            engine.setProperty('rate', 160) 
        except Exception as e:
            print(f"Failed to initialize TTS engine: {e}")
            return

        while not self.stop_event.is_set():
            try:
                text = self.message_queue.get(timeout=0.2)
                print(f"[Voice]: {text}")
                engine.say(text)
                engine.runAndWait()
                self.message_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in speech loop: {e}")

    def announce(self, text):
        """
        Add a message to the queue if strictly outside cooldown window.
        """
        current_time = time.time()
        
        # Cooldown Logic
        if text in self.last_said:
            elapsed = current_time - self.last_said[text]
            if elapsed < self.cooldown_time:
                return  # Skip simple repeat
        
        self.last_said[text] = current_time
        self.message_queue.put(text)

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join()
