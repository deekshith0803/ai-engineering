import dotenv
import os
from openai import OpenAI
import tiktoken
# from transformers import AutoTokenizer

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
        self.iteration = 0

    def summarize_message(self):
        if self.iteration % 5 != 0:
            return
        
        system_message = [m for m in self.messages if m['role'] == "system"]
        other_message = [m for m in self.messages if m['role'] != "system"]

        early_message, last_message = (other_message[0:5], other_message[5:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    'role':'system', 
                    "content": "Summerize this message concisely, keeping key facts and decisions"
                }, *early_message
            ]
        )

        summarized_message = {
            'role': 'system',
            'content':f'''This is a summary of the five early message
            {response.choices[0].message.content}
            '''
        }
        self.messages = [*system_message, summarized_message, *last_message]

        print('summarisation was successfully...')
 
    def trim_message(self, max_len = 4):
        if len(self.messages) < max_len:
            return

        system_message = [m for m in self.messages if m['role'] == "system"]
        other_message = [m for m in self.messages if m['role'] != "system"]

        trimed_message = other_message[-max_len:]

        self.messages = [*system_message, *trimed_message]

    def bot(self, message):

        self.messages.append({
            'role': 'user',
            'content': message
        })
    
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.messages,
            stream=True,
        )
    
        response_message = ""
    
        for chunk in response:
        
            if chunk.choices:
                delta = chunk.choices[0].delta.content
    
                if delta:
                    print(delta, end="", flush=True)
                    response_message += delta
    
            if chunk.usage is not None:
                self.total_token += chunk.usage.total_tokens
                self.input_token += chunk.usage.prompt_tokens
                self.output_token += chunk.usage.completion_tokens
    
        print()

        self.messages.append({
            'role': 'assistant',
            'content': response_message
        })

        # self.trim_message()
        self.summarize_message()

        # response_message = response.choices[0].message.content
        # self.messages.append({
        #         'role':'assistant', 
        #         'content':response_message
        #     })
        # self.total_token += response.usage.total_tokens
        # self.input_token += response.usage.prompt_tokens
        # self.output_token += response.usage.completion_tokens
        return response_message
    
    def chat(self):
        encoding = tiktoken.get_encoding('cl100k_base')
        # tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        while True:
            self.iteration += 1
            user_input = input("Ask something : (type 'q' to terminate) ").strip().lower()
            if user_input == 'q':
                print('Good luck have a nice day')
                break
            token_count = len(encoding.encode(user_input))
            # tokenizer_count = len(tokenizer.encode(user_input))

            # print(token_count)
            # print(tokenizer_count)

            if token_count > 10:
                print('Your prompt exceeded the linit, Try a shoter one, please')
                continue

            # if self.total_token > 1000:
            #     print("Unfotrunately, you reach your otal token limit for today")
            #     break

            self.bot(user_input)
            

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