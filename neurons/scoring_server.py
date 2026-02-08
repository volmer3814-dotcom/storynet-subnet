"""
FastAPI Server for StoryNet Task Creation and Scoring
======================================================

This server provides two endpoints:
1. POST /create_task - Create a story generation task
2. POST /score_response - Score a miner's response

Usage:
    uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import json
import os
import random
import sys
from typing import Dict, Any, Optional, Tuple
from collections import deque

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from template.protocol import (
    StoryGenerationSynapse,
    create_blueprint_synapse,
    create_characters_synapse,
    create_story_arc_synapse,
    create_chapters_synapse
)
from scoring import (
    calculate_technical_score,
    calculate_structure_score,
    calculate_content_score,
    calculate_narrative_score
)

app = FastAPI(
    title="StoryNet Scoring API",
    description="API for creating tasks and scoring miner responses",
    version="1.0.0"
)

# Sample prompts for task generation
SAMPLE_PROMPTS = [
    "一个关于赛博朋克黑客的故事",
    "一个关于太空探险的故事",
    "一个古代武侠传奇故事",
    "一个末日生存的故事",
    "一个都市悬疑推理故事",
    "一个奇幻魔法世界的故事",
    "一个时间旅行的故事",
    "一个AI觉醒的故事"
]

# Task distribution
TASK_DISTRIBUTION = {
    "blueprint": 0.40,
    "characters": 0.25,
    "story_arc": 0.25,
    "chapters": 0.10
}

# History for plagiarism detection (in-memory, limited size)
history = deque(maxlen=1000)


# Request/Response Models
class CreateTaskRequest(BaseModel):
    """Request to create a task."""
    task_type: str = Field(..., description="Task type: 'blueprint', 'characters', 'story_arc', or 'chapters'")
    user_input: Optional[str] = Field(None, description="User's story request. If not provided, a random prompt will be used.")
    block: Optional[int] = Field(None, description="Block number for deterministic selection. If not provided, random selection will be used.")


class ScoreRequest(BaseModel):
    """Request to score a miner's response."""
    output_data: Dict[str, Any] = Field(..., description="Miner's response output data")
    task_type: str = Field(..., description="Task type")
    context: Dict[str, Any] = Field(..., description="Task context (user_input, blueprint, etc.)")
    generation_time: float = Field(0.0, description="Time taken to generate in seconds")
    model_info: Optional[Dict[str, Any]] = Field(None, description="Model information from miner")


class ScoreResponse(BaseModel):
    """Response containing scoring results."""
    final_score: float = Field(..., description="Final score (0-100)")
    breakdown: Dict[str, Any] = Field(..., description="Detailed scoring breakdown")


def create_task(task_type: str, block: Optional[int] = None, user_input: Optional[str] = None) -> Tuple[StoryGenerationSynapse, Dict[str, Any]]:
    """
    Create a task synapse with mock context.

    Args:
        task_type: Type of task to create
        block: Optional block number for deterministic selection
        user_input: Optional user input. If not provided, will use random or block-based selection

    Returns:
        Tuple of (synapse, context)
    """
    # Use block for deterministic selection if provided
    if block is not None:
        state = random.getstate()
        random.seed(block + 1000)
        selected_prompt = random.choice(SAMPLE_PROMPTS)
        random.setstate(state)
    elif user_input:
        selected_prompt = user_input
    else:
        selected_prompt = random.choice(SAMPLE_PROMPTS)

    context = {"user_input": selected_prompt}

    if task_type == "blueprint":
        synapse = create_blueprint_synapse(selected_prompt)

    elif task_type == "characters":
        # Mock blueprint for characters task
        mock_blueprint = {
            "title": "Sample Story",
            "genre": "Sci-Fi",
            "setting": "Future World",
            "core_conflict": "Human vs AI",
            "themes": ["Technology", "Ethics"],
            "tone": "Suspenseful",
            "target_audience": "Adults"
        }
        synapse = create_characters_synapse(mock_blueprint, selected_prompt)
        context["blueprint"] = mock_blueprint

    elif task_type == "story_arc":
        # Mock blueprint and characters
        mock_blueprint = {
            "title": "Sample Story",
            "genre": "Sci-Fi",
            "setting": "Future World",
            "core_conflict": "Human vs AI",
            "themes": ["Technology", "Ethics"],
            "tone": "Suspenseful",
            "target_audience": "Adults"
        }
        mock_characters = [
            {"id": "protagonist", "name": "Hero", "archetype": "Hero"},
            {"id": "ally", "name": "Ally", "archetype": "Helper"},
            {"id": "rival", "name": "Rival", "archetype": "Villain"},
            {"id": "mentor", "name": "Mentor", "archetype": "Sage"},
            {"id": "wildcard", "name": "Wildcard", "archetype": "Mystery"}
        ]
        synapse = create_story_arc_synapse(mock_blueprint, mock_characters, selected_prompt)
        context["blueprint"] = mock_blueprint
        context["characters"] = mock_characters

    elif task_type == "chapters":
        # Mock complete context
        mock_blueprint = {"title": "Sample Story"}
        mock_characters = []
        mock_story_arc = {
            "title": "Sample Story",
            "chapters": [{"id": i} for i in range(1, 13)]
        }
        chapter_ids = [1]
        synapse = create_chapters_synapse(
            mock_blueprint, mock_characters, mock_story_arc,
            chapter_ids, selected_prompt
        )
        context["blueprint"] = mock_blueprint
        context["characters"] = mock_characters
        context["story_arc"] = mock_story_arc

    else:
        raise ValueError(f"Invalid task_type: {task_type}")

    return synapse, context


def apply_model_quality_multiplier(
    base_score: float,
    model_info: Optional[Dict[str, Any]]
) -> Tuple[float, Dict[str, Any]]:
    """
    Apply model quality policy to adjust score.

    Args:
        base_score: Base score from content/structure/technical evaluation (0-100)
        model_info: Model information from miner

    Returns:
        Tuple of (adjusted_score, multiplier_breakdown)
    """
    multiplier_info = {
        "mode_multiplier": 1.0,
        "model_bonus": 1.0,
        "penalty": 1.0,
        "final_multiplier": 1.0
    }

    # Default policy (can be loaded from config file if needed)
    default_policy = {
        "min_quality_score": 0.6,
        "mode_multipliers": {
            "local": 1.0,
            "vllm": 1.0,
            "custom": 1.0,
            "api": 1.0,
            "unknown": 1.0
        },
        "recommended_models": [],
        "blacklisted_models": [],
        "penalties": {
            "no_model_info": 1.0
        }
    }

    # Check if model_info is missing or unknown
    if not model_info or model_info.get("mode") == "unknown":
        penalty = default_policy["penalties"]["no_model_info"]
        multiplier_info["penalty"] = penalty
        multiplier_info["final_multiplier"] = penalty
        final_score = base_score * penalty
        return final_score, multiplier_info

    mode = model_info.get("mode", "unknown")
    model_name = model_info.get("name", "unknown")

    # 1. Apply mode multiplier
    mode_multipliers = default_policy["mode_multipliers"]
    mode_mult = mode_multipliers.get(mode, 1.0)
    multiplier_info["mode_multiplier"] = mode_mult

    # 2. Check blacklist (instant disqualification)
    blacklist = default_policy["blacklisted_models"]
    if any(blacklisted in model_name for blacklisted in blacklist):
        return 0.0, multiplier_info

    # 3. Check recommended models for bonus
    model_bonus = 1.0
    for rec_model in default_policy["recommended_models"]:
        if rec_model["name"] in model_name:
            model_bonus = rec_model.get("bonus", 1.0)
            multiplier_info["model_bonus"] = model_bonus
            break

    # Calculate final multiplier
    final_multiplier = mode_mult * model_bonus
    multiplier_info["final_multiplier"] = final_multiplier

    # Apply multiplier
    final_score = base_score * final_multiplier

    # Apply minimum quality threshold
    min_quality = default_policy["min_quality_score"]
    normalized_score = base_score / 100.0
    if normalized_score < min_quality:
        return 0.0, multiplier_info

    return final_score, multiplier_info


def score_response(
    output_data: Dict[str, Any],
    context: Dict[str, Any],
    task_type: str,
    generation_time: float = 0.0,
    model_info: Optional[Dict[str, Any]] = None
) -> Tuple[float, Dict[str, Any]]:
    """
    Score a miner's response using the scoring workflow.

    Args:
        output_data: Miner's response output data
        context: Task context
        task_type: Type of task
        generation_time: Time taken to generate
        model_info: Model information from miner

    Returns:
        Tuple of (final_score, breakdown)
    """
    # Initialize breakdown
    breakdown = {
        "technical": 0.0,
        "structure": 0.0,
        "content": 0.0,
        "narrative": 0.0,
        "total": 0.0
    }

    if not output_data:
        return 0.0, breakdown

    # Create a temporary synapse to get required fields
    temp_synapse = StoryGenerationSynapse(task_type=task_type)
    required_fields = temp_synapse.get_required_output_fields()

    # 1. Technical Score (20 points) - Objective, rule-based
    output_json_str = json.dumps(output_data, ensure_ascii=False)
    tech_score_raw, tech_breakdown = calculate_technical_score(
        output_json_str,
        generation_time,
        task_type,
        required_fields
    )
    # Scale from 30 to 20 points
    tech_score = tech_score_raw * (20.0 / 30.0)
    breakdown["technical"] = tech_score
    breakdown["technical_breakdown"] = tech_breakdown

    # 2. Structure Score (30 points) - Objective, rule-based
    struct_score_raw, struct_breakdown = calculate_structure_score(
        output_data,
        task_type
    )
    # Scale from 40 to 30 points
    struct_score = struct_score_raw * (30.0 / 40.0)
    breakdown["structure"] = struct_score
    breakdown["structure_breakdown"] = struct_breakdown

    # 3. Content Score (20 points) - Semi-objective, heuristic-based
    history_list = [h["output_data"] for h in list(history)[-20:]] if history else []
    content_score_raw, content_breakdown = calculate_content_score(
        output_data,
        context,
        task_type,
        history=history_list,
        use_embeddings=False
    )
    # Scale from 30 to 20 points
    content_score = content_score_raw * (20.0 / 30.0)
    breakdown["content"] = content_score
    breakdown["content_breakdown"] = content_breakdown

    # 4. Narrative Merit Score (30 points) - AI-based evaluation
    narrative_score, narrative_breakdown = calculate_narrative_score(
        output_data,
        context,
        task_type
    )
    breakdown["narrative"] = narrative_score
    breakdown["narrative_breakdown"] = narrative_breakdown

    # Base score (0-100)
    base_score = tech_score + struct_score + content_score + narrative_score
    breakdown["base_score"] = base_score

    # Apply model quality multiplier
    final_score, multiplier_breakdown = apply_model_quality_multiplier(
        base_score,
        model_info
    )

    # Add multiplier info to breakdown
    breakdown["model_quality"] = multiplier_breakdown
    breakdown["total"] = final_score

    # Record in history for plagiarism detection
    history.append({
        "task_type": task_type,
        "output_data": output_data,
        "score": final_score
    })

    return final_score, breakdown


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "StoryNet Scoring API",
        "version": "1.0.0",
        "endpoints": {
            "create_task": "POST /create_task",
            "score_response": "POST /score_response"
        }
    }


@app.post("/create_task")
async def create_task_endpoint(request: CreateTaskRequest):
    """
    Create a story generation task.

    This endpoint creates a task similar to how the validator creates tasks.
    """
    try:
        # Validate task_type
        if request.task_type not in ["blueprint", "characters", "story_arc", "chapters"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid task_type: {request.task_type}. Must be one of: blueprint, characters, story_arc, chapters"
            )

        # Create task
        synapse, context = create_task(
            task_type=request.task_type,
            block=request.block,
            user_input=request.user_input
        )

        # Convert synapse to dict for response
        synapse_dict = {
            "task_type": synapse.task_type,
            "user_input": synapse.user_input,
            "blueprint": synapse.blueprint,
            "characters": synapse.characters,
            "story_arc": synapse.story_arc,
            "chapter_ids": synapse.chapter_ids,
            "protocol_version": synapse.protocol_version
        }

        return synapse_dict

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating task: {str(e)}")


@app.post("/score_response", response_model=ScoreResponse)
async def score_response_endpoint(request: ScoreRequest):
    """
    Score a miner's response.

    This endpoint uses the same scoring workflow as the validator.
    """
    try:
        # Validate task_type
        if request.task_type not in ["blueprint", "characters", "story_arc", "chapters"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid task_type: {request.task_type}. Must be one of: blueprint, characters, story_arc, chapters"
            )

        # Score response
        final_score, breakdown = score_response(
            output_data=request.output_data,
            context=request.context,
            task_type=request.task_type,
            generation_time=request.generation_time,
            model_info=request.model_info
        )

        return ScoreResponse(
            final_score=final_score,
            breakdown=breakdown
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error scoring response: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("neurons.scoring_server:app", host="0.0.0.0", port=8001, reload=True)

