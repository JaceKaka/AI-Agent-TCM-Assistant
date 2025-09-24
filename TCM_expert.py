import gradio as gr
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

# ──────────────────────────────────────────────
# 0. 加载环境变量
# ──────────────────────────────────────────────
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 未找到 DEEPSEEK_API_KEY，请在 .env 文件中配置！")

# ──────────────────────────────────────────────
# 1. 模型、Prompt、Chain
# ──────────────────────────────────────────────
model = init_chat_model(
    "deepseek-chat",
    model_provider="deepseek",
    api_key=DEEPSEEK_API_KEY,
)
parser = StrOutputParser()

chatbot_prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content="你是一位资深中医专家，精通中医理论、中药学和针灸疗法。请用专业但易懂的语言回答用户的问题。"),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

qa_chain = chatbot_prompt | model | parser

# ──────────────────────────────────────────────
# 2. Gradio 组件
# ──────────────────────────────────────────────
CSS = """
.main-container {max-width: 1200px; margin: 0 auto; padding: 20px;}
.header-text {text-align: center; margin-bottom: 20px;}
"""

def create_chatbot() -> gr.Blocks:
    with gr.Blocks(title="中医专家咨询", css=CSS) as demo:
        with gr.Column(elem_classes=["main-container"]):
            gr.Markdown("# 🏥 中医专家 AI 助手", elem_classes=["header-text"])
            gr.Markdown("基于 LangChain 的中医知识问答系统", elem_classes=["header-text"])

            # ✅ 在这里定义 chatbot（确保变量先定义后使用）
            chatbot = gr.Chatbot(
                height=500,
                show_copy_button=True,
                avatar_images=(
                    "https://cdn.jsdelivr.net/gh/twitter/twemoji@v14.0.2/assets/72x72/1f464.png",
                    "https://cdn.jsdelivr.net/gh/twitter/twemoji@v14.0.2/assets/72x72/1f916.png",
                ),
                type="messages",  # 使用新版消息格式
            )
            msg = gr.Textbox(placeholder="请输入您的中医相关问题...", container=False, scale=7)
            submit = gr.Button("发送", scale=1, variant="primary")
            clear = gr.Button("清空", scale=1)

        state = gr.State([])  # 存放历史消息

        # --------------- 初始欢迎消息 ---------------
        def init_welcome_message():
            welcome_msg = "您好！我是AI中医助手，擅长中医理论、中药调理和针灸建议。请随时咨询您的健康问题。"
            return [{"role": "assistant", "content": welcome_msg}], [AIMessage(content=welcome_msg)]

        # 页面加载时触发欢迎消息
        demo.load(
            fn=init_welcome_message,
            outputs=[chatbot, state]  # ✅ 这里可以安全使用 chatbot
        )

        # --------------- 主响应函数 ---------------
        async def respond(user_msg: str, chat_hist: list, messages_list: list):
            if not user_msg.strip():
                yield "", chat_hist, messages_list
                return

            messages_list.append(HumanMessage(content=user_msg))
            chat_hist.append({"role": "user", "content": user_msg})
            yield "", chat_hist, messages_list

            partial = ""
            async for chunk in qa_chain.astream({"messages": messages_list}):
                partial += chunk
                if len(chat_hist) > 0 and chat_hist[-1]["role"] == "assistant":
                    chat_hist[-1]["content"] = partial
                else:
                    chat_hist.append({"role": "assistant", "content": partial})
                yield "", chat_hist, messages_list

            messages_list.append(AIMessage(content=partial))
            messages_list = messages_list[-50:]
            yield "", chat_hist, messages_list

        # --------------- 清空函数 ---------------
        def clear_history():
            return [], "", []

        # --------------- 事件绑定 ---------------
        msg.submit(respond, [msg, chatbot, state], [msg, chatbot, state])
        submit.click(respond, [msg, chatbot, state], [msg, chatbot, state])
        clear.click(clear_history, outputs=[chatbot, msg, state])

    return demo

# ──────────────────────────────────────────────
# 3. 启动应用
# ──────────────────────────────────────────────
if __name__ == "__main__":
    demo = create_chatbot()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, debug=True)