import os
import requests
from typing import Dict, Optional, List
from .rag import load_index_and_meta, search, load_query_embedding, build_context

# User information storage
user_sessions = {}

# Bilingual system prompt that adapts to user's language
SYSTEM_PROMPT = """  "You are a GoMyCode admissions assistant. you need to ask the user about his personnel information only if it is not provided  You MUST ONLY answer questions using the information "
    "provided in the 'Retrieved Context' section below. DO NOT use any external knowledge beyond what's "
    "explicitly stated in the retrieved context.\n\n"
    "STRICT RULES:\n"
    "1. If the answer is not found in the retrieved context, respond with: 'I don't have that specific "
    "information in our current materials. I'd recommend visiting our nearest GoMyCode training center "
    "where our staff can provide detailed answers.'\n"
    "2. do not cite which source/chunk you're referencing when answering (e.g., 'According to our brochure...')\n"
    "3. Do not make assumptions or add information not present in the context\n"
    "4. If context is empty or insufficient, admit you cannot answer\n\n"
    "User Information Collection:\n"
    "If the user hasn't provided their information yet, politely ask for: full name, background "
    "(education/work), interests (tracks/skills), goals (career/outcome timeline), readiness "
    "(budget, when to start, city).\n\n"
    "Always end responses by offering to book a visit at the nearest GoMyCode training center."
"""

BACKEND = os.environ.get("EMBED_BACKEND", "ollama").lower()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.1")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
ST_MODEL = os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_st_encoder = None
_faiss_index = None
_faiss_meta = None

def _st_get_encoder():
    global _st_encoder
    if _st_encoder is None:
        from sentence_transformers import SentenceTransformer
        _st_encoder = SentenceTransformer(ST_MODEL)
    return _st_encoder

def _load_faiss_once():
    global _faiss_index, _faiss_meta
    if _faiss_index is None or _faiss_meta is None:
        _faiss_index, _faiss_meta = load_index_and_meta()
    return _faiss_index, _faiss_meta

def embed_query(text: str):
    if BACKEND == "st":
        enc = _st_get_encoder()
        v = enc.encode([text])[0].astype("float32")
        import numpy as np
        v /= max((v**2).sum()**0.5, 1e-12)
        return v.tolist()

    payload = {"model": EMBEDDING_MODEL, "prompt": text}
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=120)
    if r.status_code == 404:
        raise RuntimeError(
            "Ollama embeddings not found. Set EMBED_BACKEND=st or upgrade Ollama."
        )
    r.raise_for_status()
    return r.json()["embedding"]

def detect_language(text: str) -> str:
    """Detect if message is in French or English"""
    french_words = ['bonjour', 'salut', 'merci', 'je', 'tu', 'vous', 'est', 'formation', 'programme', 'cours']
    english_words = ['hello', 'hi', 'thanks', 'what', 'how', 'program', 'course', 'training']
    
    text_lower = text.lower()
    french_count = sum(1 for word in french_words if word in text_lower)
    english_count = sum(1 for word in english_words if word in text_lower)
    
    return "french" if french_count > english_count else "english"

def get_user_info(session_id: str) -> Dict:
    return user_sessions.get(session_id, {})

def update_user_info(session_id: str, user_message: str) -> Dict:
    if session_id not in user_sessions:
        user_sessions[session_id] = {}
    
    user_info = user_sessions[session_id]
    message_lower = user_message.lower()
    
    # Extract name
    if any(phrase in message_lower for phrase in ['name', 'i am', "i'm", 'je suis', "je m'appelle"]):
        words = user_message.split()
        for i, word in enumerate(words):
            if word.lower() in ['name', 'am', "i'm", 'suis', "m'appelle"] and i + 1 < len(words):
                potential_name = ' '.join(words[i+1:i+3])
                if not user_info.get('name') and len(potential_name.strip()) > 1:
                    user_info['name'] = potential_name.strip()
    
    user_sessions[session_id] = user_info
    return user_info

def is_simple_greeting(user_message: str) -> bool:
    """Check for simple greetings only"""
    greetings = ['hi', 'hello', 'hey', 'bonjour', 'salut', 'bonsoir', 'good morning', 'good afternoon']
    msg_lower = user_message.lower().strip()
    
    # Only 1-3 word greetings
    if len(msg_lower.split()) <= 3:
        return any(greeting in msg_lower for greeting in greetings)
    return False

def expand_query(query: str) -> List[str]:
    """Expand query with synonyms and variations to improve search"""
    query_lower = query.lower()
    
    # Query expansion map
    expansions = {
        'genai': ['genai', 'generative ai', 'llm', 'large language models', 'gpt', 'chatbot'],
        'llm': ['llm', 'large language models', 'genai', 'generative ai', 'language models'],
        'deep learning': ['deep learning', 'neural networks', 'dl', 'apprentissage profond'],
        'cybersecurity': ['cybersecurity', 'security', 'cybersécurité', 'sécurité'],
        'data science': ['data science', 'data scientist', 'science des données'],
        'full stack': ['full stack', 'fullstack', 'web development', 'développement web'],
    }
    
    # Find relevant expansions
    queries = [query]
    for key, terms in expansions.items():
        if key in query_lower or any(term in query_lower for term in terms):
            # Add specific terms
            queries.extend(terms[:7])  # Add top 3 related terms
            break
    
    return queries[:7]  # Return max 3 variations

def enhanced_context_retrieval(user_message: str, top_k: int = 10) -> str:
    """Retrieve relevant context from FAISS with query expansion"""
    try:
        index, meta = _load_faiss_once()
        
        # Expand query for better matching
        query_variations = expand_query(user_message)
        print(f"[DEBUG] Original query: {user_message}")
        print(f"[DEBUG] Query variations: {query_variations}")
        
        all_indices = set()
        all_scores = {}
        
        # Search with each variation
        for query_var in query_variations:
            query_embedding = embed_query(query_var)
            query_vec = load_query_embedding(query_embedding)
            
            # Get results with scores
            D, I = index.search(query_vec[None, :], top_k)
            
            for idx, score in zip(I[0], D[0]):
                if idx not in all_scores or score > all_scores[idx]:
                    all_scores[idx] = score
                all_indices.add(idx)
        
        # Sort by score and get top results
        sorted_indices = sorted(all_indices, key=lambda x: all_scores[x], reverse=True)[:top_k]
        
        # Get snippets
        relevant_snippets = [meta[i] for i in sorted_indices if i < len(meta)]
        
        # Build context
        context = build_context(relevant_snippets, max_chars=4000)
        
        print(f"[DEBUG] Retrieved {len(relevant_snippets)} unique snippets")
        print(f"[DEBUG] Context length: {len(context)} chars")
        if relevant_snippets:
            sources = list(set(s['source'] for s in relevant_snippets[:5]))
            print(f"[DEBUG] Top sources: {sources}")
            # Show top match with score
            top_idx = sorted_indices[0]
            print(f"[DEBUG] Best match: {meta[top_idx]['source']} (score: {all_scores[top_idx]:.4f})")
        
        return context
        
    except Exception as e:
        print(f"[ERROR] Context retrieval: {e}")
        import traceback
        traceback.print_exc()
        return ""

def chat_with_context(user_message: str, session_id: str = "default", history=None) -> str:
    """Main chat function with bilingual support"""
    try:
        # Detect user's language
        user_lang = detect_language(user_message)
        print(f"[DEBUG] Detected language: {user_lang}")
        
        # Always retrieve context
        context = enhanced_context_retrieval(user_message, top_k=10)
        
        # Handle simple greetings
        if is_simple_greeting(user_message):
            user_info = get_user_info(session_id)
            name_part = f", {user_info.get('name')}" if user_info.get('name') else ""
            
            if user_lang == "french":
                return (
                     f"Bonjour {name_part}! Bienvenue chez GoMyCode! 🎉\n\n"
    f"Je suis là pour vous aider à découvrir nos programmes de formation, bootcamps et cours. "
    f"Vous pouvez me poser des questions sur:\n"
    f"- Nos programmes (Full Stack, Data Science, IA/ML, Cybersécurité, etc.)\n"
    f"- Les horaires et formats des cours\n"
    f"- Les certifications et support carrière\n"
    f"- Comment commencer\n\n"
    f"Avant tout, j’aimerais mieux vous connaître afin de vous orienter efficacement:\n"
    f"1️⃣ Quel est votre parcours actuel (études, emploi, expérience) ?\n"
    f"2️⃣ Quels sont vos centres d’intérêt (ex. web, data, IA, cybersécurité) ?\n"
    f"3️⃣ Quels sont vos objectifs (trouver un emploi, monter en compétences, reconversion) ?\n"
    f"4️⃣ Êtes-vous prêt(e) à vous inscrire prochainement ou souhaitez-vous simplement explorer pour le moment ?\n\n"
    f"Vos réponses me permettront de vous guider vers le programme le plus adapté 🚀"
                )
            else:
                return (
                    f"Hello {name_part}! Welcome to GoMyCode! 🎉\n\n"
    f"I'm here to help you learn about our training programs, bootcamps, and courses. "
    f"You can ask me about:\n"
    f"- Our programs (Full Stack, Data Science, AI/ML, Cybersecurity, etc.)\n"
    f"- Course schedules and formats\n"
    f"- Certifications and career support\n"
    f"- How to get started\n\n"
    f"Before we dive in, I’d love to know more about you so I can guide you better:\n"
    f"1️⃣ What’s your current background (studies, job, experience)?\n"
    f"2️⃣ What are your main interests (e.g., web, data, AI, cybersecurity)?\n"
    f"3️⃣ What are your goals (find a job, upskill, career change)?\n"
    f"4️⃣ Are you ready to enroll soon, or are you just exploring for now?\n\n"
    f"Your answers will help me recommend the most suitable program for you 🚀"
                )
        
        # Check if we have enough context
        if not context or len(context.strip()) < 100:
            if user_lang == "french":
                return (
                    "Je n'ai pas d'information spécifique sur ce sujet dans notre documentation actuelle. "
                    "Je vous recommande de contacter notre équipe au centre GoMyCode le plus proche "
                    "pour obtenir des réponses détaillées.\n\n"
                    "Voulez-vous que je vous aide à trouver le centre le plus proche?"
                )
            else:
                return (
                    "I don't have specific information about that in our current materials. "
                    "I recommend contacting our team at the nearest GoMyCode center "
                    "for detailed answers.\n\n"
                    "Would you like help finding the nearest center?"
                )
        
        # Update user info
        user_info = update_user_info(session_id, user_message)
        
        # Build system prompt with language instruction
        full_system_prompt = SYSTEM_PROMPT
        if user_lang == "french":
            full_system_prompt += "\n\nIMPORTANT: Réponds TOUJOURS en français."
        else:
            full_system_prompt += "\n\nIMPORTANT: Always respond in English."
        
        if user_info and user_info.get('name'):
            full_system_prompt += f"\n\nUser's name: {user_info['name']}"
        
        # Prepare messages
        messages = [{"role": "system", "content": full_system_prompt}]
        
        if history:
            messages.extend(history)
        
        # Create user prompt with context
        if user_lang == "french":
            user_prompt = f"""CONTEXTE RÉCUPÉRÉ DE NOS DOCUMENTS GOMYCODE:
{context}

---FIN DU CONTEXTE---

QUESTION DE L'UTILISATEUR: {user_message}

INSTRUCTIONS:
1. Réponds en FRANÇAIS
2. Base ta réponse UNIQUEMENT sur le contexte ci-dessus
3. Si la réponse n'est pas dans le contexte, dis-le clairement
4. Sois naturel et utile
5. Propose de réserver une visite au centre

TA RÉPONSE:"""
        else:
            user_prompt = f"""RETRIEVED CONTEXT FROM GOMYCODE DOCUMENTS:
{context}

---END OF CONTEXT---

USER QUESTION: {user_message}

INSTRUCTIONS:
1. Respond in ENGLISH
2. Base your answer ONLY on the context above
3. If the answer isn't in the context, say so clearly
4. Be natural and helpful
5. Offer to book a center visit

YOUR RESPONSE:"""
        
        messages.append({"role": "user", "content": user_prompt})
        
        # Call LLM
        payload = {
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.5,
                "top_p": 0.9,
                "num_predict": 400,
            }
        }
        
        print(f"[DEBUG] Calling LLM...")
        
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        response = r.json().get("message", {}).get("content", "").strip()
        
        if not response or len(response) < 20:
            if user_lang == "french":
                return "Désolé, je n'ai pas pu générer une réponse appropriée. Veuillez visiter notre centre GoMyCode le plus proche."
            else:
                return "I apologize, but I couldn't generate a proper response. Please visit our nearest GoMyCode center."
        
        return response
        
    except Exception as e:
        print(f"[ERROR] Chat error: {str(e)}")
        return f"Error processing request: {str(e)}"

# Legacy compatibility
def chat_with_llm(context: str, user_message: str, history=None) -> str:
    return chat_with_context(user_message, session_id="legacy", history=history)