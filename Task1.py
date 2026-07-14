import re
import random
from datetime import datetime


class SimpleChatbot:
    """
    A rule-based chatbot that responds to user input using regex pattern matching.
    """

    def __init__(self):
        self.responses = {
            # Greetings
            r"hello|hi|hey|howdy": self.greet,
            r"good morning|good evening|good afternoon": self.greet_time,
            r"how are you|how're you": self.how_are_you,
            r"what is your name|your name": self.get_name,
            r"who are you": self.get_name,

            # Jokes & Fun
            r"tell me a joke|joke|make me laugh": self.tell_joke,
            r"tell me a fact|fact": self.tell_fact,

            # Help & Services
            r"help|what can you do": self.help_user,
            r"time|what time is it": self.tell_time,
            r"weather|how is the weather": self.tell_weather,
            r"age|how old are you": self.tell_age,

            # Farewell
            r"bye|goodbye|see you later|exit|quit": self.farewell,
        }

        self.fallback_responses = [
            "I'm not sure I understand. Could you rephrase that?",
            "Interesting! Tell me more.",
            "I'm still learning. Can you ask that differently?",
            "Hmm, I don't have an answer for that yet.",
        ]

        self.jokes = [
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the developer go broke? Because he used up all his cache!",
            "What do you call a fake noodle? An impasta!",
            "Why was the math book sad? Because it had too many problems.",
        ]

        self.facts = [
            "Octopuses have three hearts.",
            "Bananas are berries, but strawberries aren't.",
            "The Eiffel Tower can be 15 cm taller during summer.",
            "A day on Venus is longer than a year on Venus.",
        ]

    # --- Response Handlers ---

    def greet(self, match=None):
        return "Hello! How can I assist you today?"

    def greet_time(self, match=None):
        hour = datetime.now().hour
        if hour < 12:
            return "Good morning! Lovely day, isn't it?"
        elif hour < 17:
            return "Good afternoon! Hope you're having a great day."
        else:
            return "Good evening! How was your day?"

    def how_are_you(self, match=None):
        return "I'm just a program, but I'm functioning perfectly! Thanks for asking."

    def get_name(self, match=None):
        return "I'm CodSoft Bot, your virtual assistant for this internship!"

    def tell_joke(self, match=None):
        return random.choice(self.jokes)

    def tell_fact(self, match=None):
        return random.choice(self.facts)

    def help_user(self, match=None):
        return "I can greet you, tell jokes/facts, give the time, or just chat. Try saying 'hello', 'joke', 'time', or 'bye'."

    def tell_time(self, match=None):
        now = datetime.now()
        return f"The current time is {now.strftime('%I:%M %p')}."

    def tell_weather(self, match=None):
        return "I don't have live weather data, but I bet it's sunny in your heart!"

    def tell_age(self, match=None):
        return "I was born in 2024, so I'm just a baby in AI years!"

    def farewell(self, match=None):
        return "Goodbye! It was nice chatting with you. Come back anytime!"

    # --- Core Logic ---

    def get_response(self, user_input):
        """
        Process user input and return appropriate response.
        """
        user_input = user_input.strip()
        if not user_input:
            return "Please say something!"

        # Check patterns
        for pattern, handler in self.responses.items():
            if re.search(pattern, user_input, re.IGNORECASE):
                response = handler()
                return response

        # Random fallback response
        return random.choice(self.fallback_responses)

    def run(self):
        """
        Start the chat loop.
        """
        print("\n" + "=" * 50)
        print("🤖 CodSoft Chatbot")
        print("Type 'bye' or 'exit' to end the chat.")
        print("=" * 50 + "\n")

        while True:
            try:
                user_input = input("You: ")
                response = self.get_response(user_input)
                print(f"Bot: {response}")

                # Exit condition
                if re.search(r"bye|goodbye|exit|quit", user_input, re.IGNORECASE):
                    break
            except KeyboardInterrupt:
                print("\nBot: Goodbye!")
                break
            except Exception as e:
                print(f"Bot: Oops! Something went wrong. {e}")


# --- Run the Chatbot ---
if __name__ == "__main__":
    bot = SimpleChatbot()
    bot.run()