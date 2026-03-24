import requests, uuid
u = str(uuid.uuid4())
resp = requests.post('http://localhost:8000/api/chat', headers={'x-api-key':'chatbot-123','Content-Type':'application/json'}, json={'conversation_id':u,'message':'how do I login to the agent desktop','user_id':'u1','channel':'web'})
print(resp.status_code)
print(resp.text)
