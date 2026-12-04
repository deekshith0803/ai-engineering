import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.messages = [
            {
                'role':'system', 
                  "content":
                    "You are Peanut, a friendly and helpful AI assistant."
                    "Introduce yourself briefly in your very first reply only. "
                    "Keep every response concise, direct, and easy to understand."
            }
        ]
        self.total_token = 0
        self.input_token = 0
        self.output_token = 0

    def bot(self, message):
        message=self.messages.append({
                'role':'user', 
                'content':message
            })
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.messages
        )
        response_message = response.choices[0].message.content
        self.messages.append({
                'role':'assistant', 
                'content':response_message
            })
        self.total_token += response.usage.total_tokens
        self.input_token += response.usage.prompt_tokens
        self.output_token += response.usage.completion_tokens
        return response_message
    
    def chat(self):
        while True:
            user_input = input("Ask something : (type 'q' to terminate) ").strip().lower()
            if user_input == 'q':
                print('Good luck have a nice day')
                break
            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
        for message in self.messages:
            print(message)

        print(f'Consumed tokes : {self.total_token}')
        print(f'$ {(self.input_token * 0.05 + self.output_token * 0.09) / 1_000_000}')
    

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

if __name__ == "__main__":
    main()