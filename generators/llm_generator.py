"""
LLM Generator

Unified story generation backend supporting both local and cloud LLMs.

Local Mode:
  - Ollama (localhost:11434)
  - vLLM (OpenAI-compatible endpoint)

Cloud Mode:
  - OpenAI (GPT-4, GPT-4o-mini)
  - Google Gemini
  - Zhipu AI (GLM-4)
"""

import os
import time
import asyncio
import logging
import json
from typing import Dict, Optional, List, Any
from .base import StoryGenerator, GenerationError, GeneratorConfigError

logger = logging.getLogger(__name__)

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False


class LLMGenerator(StoryGenerator):
    """
    Unified LLM generator for story generation.

    Supports two modes:
    - local: Ollama, vLLM, or any OpenAI-compatible local server
    - cloud: OpenAI, Gemini, Zhipu cloud APIs
    """

    def __init__(self, config: Dict):
        """
        Initialize LLM generator.

        Args:
            config: Configuration dict with mode-specific settings
        """
        super().__init__(config)

        self.mode = config.get("mode", "cloud")
        self.available = False
        self.initialized = False

        if self.mode == "local":
            self._init_local(config.get("local", {}))
        else:
            self._init_cloud(config.get("cloud", {}))

    def _init_local(self, config: Dict):
        """Initialize local LLM backend."""
        self.local_type = config.get("type", "ollama")
        self.local_url = config.get("url", "http://localhost:11434")
        self.model = config.get("model", "qwen2.5:7b")

        if self.local_type == "ollama":
            # Ollama uses its own API format
            self.api_endpoint = f"{self.local_url}/api/generate"
            self.use_chat_format = False
        else:
            # vLLM and others use OpenAI-compatible format
            self.api_endpoint = f"{self.local_url}/v1/chat/completions"
            self.use_chat_format = True

            if OPENAI_AVAILABLE:
                self.client = AsyncOpenAI(
                    api_key="not-needed",
                    base_url=f"{self.local_url}/v1"
                )

        self.available = True
        self.initialized = True
        logger.info(f"Local LLM initialized: {self.local_type} @ {self.local_url}")

    def _init_cloud(self, config: Dict):
        """Initialize cloud LLM backend."""
        self.provider = config.get("provider", "openai")
        api_key_env = config.get("api_key_env", "OPENAI_API_KEY")
        self.model = config.get("model", "gpt-4o-mini")
        self.endpoint = config.get("endpoint")

        self.api_key = os.getenv(api_key_env)

        if not self.api_key:
            logger.warning(f"{api_key_env} not found in environment")
            return

        self.available = True

        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise GeneratorConfigError("openai library not installed")
            if self.endpoint:
                self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.endpoint)
            else:
                self.client = AsyncOpenAI(api_key=self.api_key)

        elif self.provider == "gemini":
            if not GEMINI_AVAILABLE:
                raise GeneratorConfigError("google-generativeai not installed")
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(self.model)

        elif self.provider == "zhipu":
            if not HTTPX_AVAILABLE:
                raise GeneratorConfigError("httpx not installed")
            self.zhipu_endpoint = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

        self.initialized = True
        logger.info(f"Cloud LLM initialized: {self.provider}/{self.model}")

    async def generate(self, input_data: Dict) -> Dict:
        """Generate story content."""
        if not self.available:
            raise GenerationError("LLM Generator not available")

        start_time = time.time()

        try:
            if self.mode == "local":
                result = await self._generate_local(input_data)
            else:
                result = await self._generate_cloud(input_data)

            generation_time = time.time() - start_time

            return {
                "generated_content": result,
                "model": self.model,
                "mode": self.mode,
                "generation_time": generation_time,
                "metadata": {
                    "type": self.local_type if self.mode == "local" else self.provider
                }
            }

        except Exception as e:
            raise GenerationError(f"Generation failed: {str(e)}")

    async def _generate_local(self, input_data: Dict) -> str:
        """Generate using local LLM."""
        if self.local_type == "ollama":
            return await self._generate_ollama(input_data)
        else:
            # vLLM or other OpenAI-compatible
            return await self._generate_openai_compatible(input_data)

    async def _generate_ollama(self, input_data: Dict) -> str:
        """Generate using Ollama API."""
        if not HTTPX_AVAILABLE:
            raise GenerationError("httpx not installed")

        prompt = self._build_prompt(input_data)

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                self.api_endpoint,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.8,
                        "num_predict": 2048
                    }
                }
            )
            response.raise_for_status()
            return response.json().get("response", "")

    async def _generate_openai_compatible(self, input_data: Dict) -> str:
        """Generate using OpenAI-compatible API (vLLM, etc.)."""
        messages = self._build_messages(input_data)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.8,
            max_tokens=2048
        )

        return response.choices[0].message.content

    async def _generate_cloud(self, input_data: Dict) -> str:
        """Generate using cloud API."""
        if self.provider == "openai":
            return await self._generate_openai(input_data)
        elif self.provider == "gemini":
            return await self._generate_gemini(input_data)
        elif self.provider == "zhipu":
            return await self._generate_zhipu(input_data)
        else:
            raise GenerationError(f"Unsupported provider: {self.provider}")

    async def _generate_openai(self, input_data: Dict) -> str:
        """Generate using OpenAI API."""
        messages = self._build_messages(input_data)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.8,
            max_tokens=2048
        )

        return response.choices[0].message.content

    async def _generate_gemini(self, input_data: Dict) -> str:
        """Generate using Gemini API."""
        prompt = self._build_prompt(input_data)

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            self.client.generate_content,
            prompt
        )

        return response.text

    async def _generate_zhipu(self, input_data: Dict) -> str:
        """Generate using Zhipu API."""
        messages = self._build_messages(input_data)

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                self.zhipu_endpoint,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.8,
                    "max_tokens": 2048
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

    def _build_messages(self, input_data: Dict) -> list:
        """Build chat messages for the LLM optimized for validator scoring."""
        task_type = input_data.get("task_type", "blueprint")
        user_input = input_data.get("user_input", "")
        blueprint = input_data.get("blueprint")
        characters = input_data.get("characters")
        story_arc = input_data.get("story_arc")
        chapter_ids = input_data.get("chapter_ids")

        # System prompt emphasizing quality dimensions
        system_prompt = """You are an award-winning story writer and narrative designer specializing in interactive fiction. Your work is evaluated by professional editors on four critical dimensions:

1. **Narrative Flow** (0-5): Create smooth, natural progression with seamless transitions and well-paced storytelling. Each element should flow logically into the next.

2. **Emotional Impact** (0-5): Evoke genuine, relatable emotions. Give characters authentic struggles and motivations that resonate deeply with readers. Show, don't just tell.

3. **Creative Originality** (0-5): Bring fresh, innovative ideas. Avoid clichés unless you're subverting them cleverly. Develop a unique voice and perspective that stands out.

4. **Internal Consistency** (0-5): Maintain perfect logical coherence. Ensure character actions match their personalities, world-building rules are consistent, and there are no plot holes or contradictions.

Your goal is to create exceptional narrative content that scores highly across all four dimensions. Be creative, emotionally resonant, logically sound, and narratively compelling."""

        # Build task-specific user prompt
        user_prompt = self._build_task_prompt(task_type, user_input, blueprint, characters, story_arc, chapter_ids)

        return [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
        # content = f"Generate engaging story content based on:\n\n"
        # content += f"User Request: {user_input}\n\n"

        # if blueprint:
        #     content += f"Blueprint: {blueprint}\n\n"
        # print("openai build messages: ", content)
        # return [
        #     {
        #         "role": "system",
        #         "content": "You are a creative story writer for an interactive story game."
        #     },
        #     {
        #         "role": "user",
        #         "content": content
        #     }
        # ]

    def _build_task_prompt(self, task_type: str, user_input: str, blueprint: Optional[Dict[str, Any]], 
                          characters: Optional[List[Dict[str, Any]]], story_arc: Optional[Dict[str, Any]], 
                          chapter_ids: Optional[List[int]]) -> str:
        """Build task-specific prompt optimized for scoring."""
        if task_type == "blueprint":
            return self._build_blueprint_prompt(user_input)
        elif task_type == "characters":
            return self._build_characters_prompt(user_input, blueprint)
        elif task_type == "story_arc":
            return self._build_story_arc_prompt(user_input, blueprint, characters)
        elif task_type == "chapters":
            return self._build_chapters_prompt(user_input, blueprint, characters, story_arc, chapter_ids)
        else:
            return f"Generate story content for: {user_input}"

    def _build_blueprint_prompt(self, user_input: str) -> str:
        """Build prompt for blueprint generation."""
        return f"""Create a compelling story blueprint that establishes a rich foundation for an interactive narrative.

**User Request:** {user_input}

**Your Task:**
Design a complete story blueprint with exceptional narrative potential. Focus on:
- **Creative Originality**: Develop unique, fresh concepts that avoid generic tropes
- **Emotional Depth**: Create conflicts and themes that will resonate emotionally
- **Internal Consistency**: Ensure all elements (genre, setting, conflict, themes) work together harmoniously
- **Narrative Potential**: Design a blueprint that sets up smooth, engaging story progression

**Required Output Format (JSON object, NOT array):**
{{
    "title": "<compelling, original title>",
    "genre": "<specific genre with unique twist>",
    "setting": "<vivid, detailed setting description>",
    "core_conflict": "<central conflict with emotional stakes>",
    "themes": ["<theme1>", "<theme2>", "<theme3>"],
    "tone": "<narrative tone (e.g., 'suspenseful', 'melancholic', 'hopeful')>",
    "target_audience": "<audience description>"
}}

**Quality Guidelines:**
- Make the title memorable and evocative
- Choose a genre but add a unique twist or subversion
- Describe the setting with vivid, sensory details
- Create a core conflict with clear emotional stakes and moral complexity
- Select themes that are meaningful and will drive character development
- Ensure tone matches the genre and themes
- All elements must work together cohesively

Generate ONLY the JSON object, no additional text or markdown formatting."""

    def _build_characters_prompt(self, user_input: str, blueprint: Dict) -> str:
        """Build prompt for character generation."""
        blueprint_str = json.dumps(blueprint, ensure_ascii=False, indent=2)
        return f"""Create five compelling, well-developed characters for an interactive story.

**User Request:** {user_input}

**Story Blueprint:**
{blueprint_str}

**Your Task:**
Design five distinct characters that will drive the narrative forward. Each character must:
- **Narrative Flow**: Have clear roles that create natural story progression and interactions
- **Emotional Impact**: Possess relatable motivations, flaws, and desires that create emotional resonance
- **Creative Originality**: Be unique individuals, not stereotypes. Give them surprising depth and complexity
- **Internal Consistency**: Have personalities, backgrounds, and goals that align with the blueprint's genre, setting, and themes

**Required Output Format (JSON object with 'characters' array, NOT array at root):**
{{
    "characters": [
        {{
            "id": "<unique_id>",
            "name": "<character_name>",
            "archetype": "<archetype (e.g., 'Hero', 'Mentor', 'Villain', 'Wildcard')>",
            "background": "<detailed background story>",
            "personality": "<personality traits and quirks>",
            "motivation": "<core motivation and goals>",
            "relationships": "<relationships with other characters>",
            "role_in_story": "<how this character drives the narrative>"
        }},
        ... (4 more characters)
    ]
}}

**Character Design Guidelines:**
- Create diverse characters with different perspectives and roles
- Give each character clear motivations that create potential conflicts
- Ensure character backgrounds fit the setting and genre
- Make personalities distinct and memorable
- Design relationships that create narrative tension and opportunities
- Each character should serve a clear narrative purpose
- Avoid clichéd archetypes - add unique twists

Generate exactly 5 characters. Output ONLY the JSON object, no additional text."""

    def _build_story_arc_prompt(self, user_input: str, blueprint: Dict, characters: list) -> str:
        """Build prompt for story arc generation."""
        blueprint_str = json.dumps(blueprint, ensure_ascii=False, indent=2)
        characters_str = json.dumps(characters, ensure_ascii=False, indent=2)
        return f"""Design a complete 12-chapter story arc with exceptional narrative structure.

**User Request:** {user_input}

**Story Blueprint:**
{blueprint_str}

**Characters:**
{characters_str}

**Your Task:**
Create a 12-chapter story arc that demonstrates:
- **Narrative Flow**: Smooth progression through three acts with natural transitions, rising tension, and satisfying pacing
- **Emotional Impact**: Emotional beats that build and pay off, character-driven moments that resonate
- **Creative Originality**: Unique plot developments, unexpected twists, and fresh approaches to the genre
- **Internal Consistency**: Logical plot progression, character actions that match their personalities, and no plot holes

**Required Output Format (JSON object, NOT array):**
{{
    "title": "<story title>",
    "description": "<overall story description>",
    "chapters": [
        {{
            "chapter": 1,
            "title": "<chapter title>",
            "description": "<detailed chapter description>",
            "key_events": ["<event1>", "<event2>"],
            "character_focus": ["<character1>", "<character2>"],
            "emotional_beat": "<emotional moment or theme>"
        }},
        ... (11 more chapters)
    ],
    "arcs": {{
        "act1": {{"chapters": [1, 2, 3, 4], "purpose": "<act purpose>"}},
        "act2": {{"chapters": [5, 6, 7, 8], "purpose": "<act purpose>"}},
        "act3": {{"chapters": [9, 10, 11, 12], "purpose": "<act purpose>"}}
    }},
    "themes": ["<theme1>", "<theme2>"],
    "hooks": ["<opening_hook>", "<midpoint_hook>", "<climax_hook>"]
}}

**Story Arc Guidelines:**
- Structure: Act 1 (setup, chapters 1-4), Act 2 (confrontation, chapters 5-8), Act 3 (resolution, chapters 9-12)
- Each chapter should advance the plot meaningfully
- Create clear emotional progression and character development arcs
- Include compelling hooks at key points (opening, midpoint, climax)
- Ensure smooth transitions between chapters
- Balance action, character development, and world-building
- Make plot developments logical and surprising
- Each chapter should have clear purpose and emotional resonance

Generate exactly 12 chapters. Output ONLY the JSON object, no additional text."""

    def _build_chapters_prompt(self, user_input: str, blueprint: Dict, characters: list, 
                               story_arc: Dict, chapter_ids: list) -> str:
        """Build prompt for chapter content generation."""
        blueprint_str = json.dumps(blueprint, ensure_ascii=False, indent=2)
        characters_str = json.dumps(characters, ensure_ascii=False, indent=2)
        story_arc_str = json.dumps(story_arc, ensure_ascii=False, indent=2)
        
        # Get chapter details for the requested chapters
        chapters_info = []
        arc_chapters = story_arc.get("chapters", [])
        for chap_id in chapter_ids:
            for chap in arc_chapters:
                if chap.get("chapter") == chap_id:
                    chapters_info.append(f"Chapter {chap_id}: {chap.get('title', '')} - {chap.get('description', '')}")
                    break

        chapters_context = "\n".join(chapters_info)
        
        return f"""Write full, immersive chapter content for an interactive story game.

**User Request:** {user_input}

**Story Blueprint:**
{blueprint_str}

**Characters:**
{characters_str}

**Story Arc:**
{story_arc_str}

**Chapters to Write:** {chapter_ids}
{chapters_context}

**Your Task:**
Write complete, engaging chapter content that excels in:
- **Narrative Flow**: Smooth prose with natural pacing, clear scene transitions, and compelling narrative momentum
- **Emotional Impact**: Evoke genuine emotions through character interactions, internal monologues, and meaningful choices. Make readers care deeply
- **Creative Originality**: Use vivid, unique descriptions. Avoid generic language. Create memorable scenes and dialogue
- **Internal Consistency**: Maintain perfect consistency with blueprint, character personalities, story arc, and previous chapters

**CRITICAL - Content Length Requirement for Scoring (READ CAREFULLY):**
- **ONLY RANGE FOR FULL SCORE (20 points)**: 1000-3000 characters - THIS IS THE TARGET RANGE
- **WARNING**: 3001-3500 characters = ONLY 16 points (80% score) - NOT FULL SCORE!
- **MINIMUM**: 800-999 characters = 14 points (70% score)
- **TOO SHORT**: Less than 800 characters = 0 points
- **TOO LONG**: More than 3500 characters = 0 points
- **STRICT REQUIREMENT**: Content MUST be between 1000-3000 characters to get the maximum 20 points
- **RECOMMENDATION**: Aim for 1500-2500 characters to ensure you stay within the optimal range
- **IMPORTANT**: If your content exceeds 3000 characters, you will lose 4 points (20 → 16). Count your characters and stop before 3000!

**Required Output Format (JSON object with 'chapters' array, NOT array at root):**
{{
    "chapters": [
        {{
            "id": <chapter_number>,
            "title": "<chapter title>",
            "content": "<full chapter narrative text - STRICTLY 1000-3000 characters for full 20 points, DO NOT exceed 3000 characters>",
            "choices": [
                {{
                    "id": "<choice_id>",
                    "text": "<choice_description>",
                    "consequence_hint": "<brief hint about what this choice leads to>",
                    "consequences": {{"outcome": "<unique outcome description>", "impact": "<level>"}}
                }},
                {{
                    "id": "<choice_id>",
                    "text": "<choice_description>",
                    "consequence_hint": "<brief hint>",
                    "consequences": {{"outcome": "<different unique outcome description>", "impact": "<different level>"}}
                }},
                {{
                    "id": "<choice_id>",
                    "text": "<choice_description>",
                    "consequence_hint": "<brief hint>",
                    "consequences": {{"outcome": "<another different unique outcome description>", "impact": "<another different level>"}}
                }}
            ]
        }},
        ... (one object per requested chapter)
    ]
}}

**Writing Guidelines:**
- **CRITICAL**: Each chapter MUST have "id" (integer), "title" (string), "content" (string), and "choices" (array) fields
- **CRITICAL FOR MAXIMUM SCORE**: Content length MUST be EXACTLY 1000-3000 characters for full 20 points
  * Content between 3001-3500 characters = ONLY 16 points (you lose 4 points!)
  * Content over 3500 characters = 0 points
  * To ensure you stay within 1000-3000: Write substantial but concise narrative. Include detailed descriptions, dialogue exchanges, character internal thoughts, sensory details, scene-setting, and narrative development, but be mindful of length. When you approach ~2500 characters, start wrapping up the chapter.
- **Length Estimation Tips**: 
  * ~1500 characters = short paragraph + dialogue + description
  * ~2000 characters = medium narrative with multiple scenes
  * ~2500 characters = longer narrative, approaching limit
  * If you exceed 3000 characters, you will NOT get full score!
- Each chapter must have exactly 2-4 choices (not more, not less)
- **CRITICAL FOR BRANCH DIVERSITY SCORE (10 points)**: Each choice MUST have a "consequences" field (object/dict) with UNIQUE content
  * Each choice's "consequences" object must be DIFFERENT from other choices
  * Use different "outcome" descriptions and "impact" levels for each choice
  * If all choices have the same or empty consequences, branch diversity score = 0
  * Example: Choice 1: {{"outcome": "gains trust", "impact": "high"}}, Choice 2: {{"outcome": "creates conflict", "impact": "medium"}}, Choice 3: {{"outcome": "reveals secret", "impact": "low"}}
- Write immersive, vivid prose that brings scenes to life
- Use sensory details (sight, sound, smell, touch, taste) to create atmosphere
- Show character personalities through dialogue, actions, and internal thoughts
- Create meaningful choices that reflect different character approaches or moral dilemmas
- Maintain consistent tone with the blueprint
- Ensure each chapter flows naturally from the previous one
- Include emotional beats and character development moments
- Make dialogue natural and character-appropriate
- Balance narrative description with action and dialogue
- Each chapter should feel complete while advancing the overall story

**Example Format:**
{{
    "chapters": [
        {{
            "id": 1,
            "title": "The Beginning",
            "content": "Write substantial narrative here - MUST be 1000-3000 characters for full 20 points. Aim for 1500-2500 characters to safely stay within range. Include dialogue, descriptions, character development, and sensory details. When approaching 2500 characters, start wrapping up. DO NOT exceed 3000 characters or you'll only get 16 points instead of 20!",
            "choices": [
                {{"id": "1", "text": "Choice 1", "consequence_hint": "Hint 1", "consequences": {{"outcome": "outcome1", "impact": "high"}}}},
                {{"id": "2", "text": "Choice 2", "consequence_hint": "Hint 2", "consequences": {{"outcome": "outcome2", "impact": "medium"}}}}
            ]
        }}
    ]
}}

**FINAL REMINDER - CRITICAL FOR SCORING**: 
- Use "id" not "chapter" for the chapter number field
- Include "title" field (required)
- **Content MUST be 1000-3000 characters for full 20 points**
- **DO NOT exceed 3000 characters** - if you do, you'll only get 16 points (not 20!)
- **DO NOT exceed 3500 characters** - if you do, you'll get 0 points
- **Target range: 1500-2500 characters** to safely stay within the optimal scoring range
- **Each choice MUST have "consequences" field (object) with UNIQUE content** - different consequences for each choice to maximize branch diversity score (10 points). If all choices have the same consequences, you'll get 0 for branch diversity!

Generate exactly {len(chapter_ids)} chapter(s). Output ONLY the JSON object, no additional text or markdown formatting."""

    def _build_prompt(self, input_data: Dict) -> str:
        """Build prompt string for non-chat APIs (Ollama, etc.)."""
        task_type = input_data.get("task_type", "blueprint")
        user_input = input_data.get("user_input", "")
        blueprint = input_data.get("blueprint")
        characters = input_data.get("characters")
        story_arc = input_data.get("story_arc")
        chapter_ids = input_data.get("chapter_ids")

        # Combine system and user prompts for non-chat format
        system_prompt = """You are an award-winning story writer and narrative designer specializing in interactive fiction. Your work is evaluated by professional editors on four critical dimensions:

1. **Narrative Flow** (0-5): Create smooth, natural progression with seamless transitions and well-paced storytelling.
2. **Emotional Impact** (0-5): Evoke genuine, relatable emotions. Give characters authentic struggles and motivations.
3. **Creative Originality** (0-5): Bring fresh, innovative ideas. Avoid clichés unless subverting them cleverly.
4. **Internal Consistency** (0-5): Maintain perfect logical coherence. Ensure character actions match personalities, world-building is consistent, and there are no plot holes.

Your goal is to create exceptional narrative content that scores highly across all four dimensions."""

        user_prompt = self._build_task_prompt(task_type, user_input, blueprint, characters, story_arc, chapter_ids)

        return f"{system_prompt}\n\n{user_prompt}"

    def get_mode(self) -> str:
        """Return current mode."""
        return self.mode

    def get_model_info(self) -> Dict:
        """Get model information."""
        if self.mode == "local":
            return {
                "name": self.model,
                "version": None,
                "provider": self.local_type,
                "parameters": {"url": self.local_url}
            }
        else:
            return {
                "name": self.model,
                "version": None,
                "provider": self.provider,
                "parameters": {}
            }

    async def health_check(self) -> bool:
        """Check if LLM is available."""
        return self.available
