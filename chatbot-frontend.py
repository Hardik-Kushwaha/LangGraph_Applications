import streamlit as st
from chatbot_backend import chatbot, getThreads
from langchain_core.messages import HumanMessage, AIMessage
from uuid import uuid4

# Utility Functions
generate_thread_id = lambda: uuid4()
def load_conversation(thread_id):
    st.session_state['thread_id'] = thread_id
    messages = chatbot.get_state(config={
            'configurable': {
                'thread_id': thread_id
            }
        }
    )
    temp = messages.values.get('message_history',[])
    messages = []
    for obj in temp: 
        if isinstance(obj,HumanMessage): role = 'user'
        else: role = 'assistant'
        msg = obj.content
        messages.append({'role':role, 'message': msg})
    st.session_state['messages'] = messages

def new_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    st.session_state['chat_threads'].append(thread_id)
    st.session_state['messages'] = []


# Session Management
if 'messages' not in st.session_state: st.session_state['messages'] = []
if 'chat_threads' not in st.session_state: st.session_state['chat_threads'] = getThreads()
if 'thread_id' not in st.session_state: 
    st.session_state['thread_id'] = generate_thread_id()
    st.session_state['chat_threads'].append(st.session_state['thread_id'])

# SideBar
st.sidebar.title('My Conversations')
if st.sidebar.button('+ New Chat'): new_chat()
for thread_id in reversed(st.session_state['chat_threads']):
    user_input = 'New Chat'
    temp = chatbot.get_state(config={'configurable': {'thread_id':thread_id}}).values.get('message_history',[])
    if temp: user_input = temp[0].content
    header = user_input[:min(20,len(user_input))] + '...'
    if st.sidebar.button(header): load_conversation(thread_id)


# Main UI
for message in st.session_state['messages']: 
    with st.chat_message(message['role']): st.text(message['message'])
CONFIG = {
    'configurable': {
        'thread_id': st.session_state['thread_id']
    }
}
user_input = st.chat_input('Type Here...')
if user_input:
    with st.chat_message('user'): st.text(user_input)
    st.session_state['messages'].append({'role':'user','message':user_input})
    
    with st.chat_message('assistant'): 
        reply = st.write_stream(
            msg_chunk.content for msg_chunk,metadata in chatbot.stream({'message_history':[HumanMessage(content=user_input)]}, config=CONFIG, stream_mode='messages') if isinstance(msg_chunk, AIMessage)
        )

    if reply: st.session_state['messages'].append({'role':'assistant','message':reply})