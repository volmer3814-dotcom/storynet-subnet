"""
FastAPI Server for StoryNet Miner
==================================

Simple FastAPI server that wraps the StoryMiner.forward() method.

Usage:
    uvicorn neurons.server:app --host 0.0.0.0 --port 8000
"""

import os
import sys
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import bittensor as bt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from template.protocol import StoryGenerationSynapse
from neurons.miner import StoryMiner


# FastAPI app
app = FastAPI(title="StoryNet Miner API", version="1.0.0")

# Global miner instance
miner: Optional[StoryMiner] = None


class StoryRequest(BaseModel):
    """Request model for story generation."""
    task_type: str
    user_input: str = ""
    blueprint: Optional[Dict[str, Any]] = None
    characters: Optional[List[Dict[str, Any]]] = None
    story_arc: Optional[Dict[str, Any]] = None
    chapter_ids: Optional[List[int]] = None


def create_minimal_config() -> bt.Config:
    """Create a minimal Bittensor config for the miner."""
    # Create a minimal config without requiring command line args
    config = bt.Config()
    
    # Set minimal required values
    config.netuid = 92
    config.wallet = bt.Config()
    config.wallet.name = "wolf"
    config.wallet.hotkey = "wolf-1"
    config.subtensor = bt.Config()
    config.subtensor.network = "finney"
    config.logging = bt.Config()
    config.logging.info = True
    config.logging.debug = False
    config.axon = bt.Config()
    config.axon.port = 8091
    
    return config


@app.on_event("startup")
async def startup_event():
    """Initialize miner on startup."""
    global miner
    try:
        config = create_minimal_config()
        miner = StoryMiner(config)
        print("✅ Miner initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize miner: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "StoryNet Miner API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    if miner is None:
        raise HTTPException(status_code=503, detail="Miner not initialized")
    return {"status": "healthy", "miner_initialized": True}


@app.post("/forward")
async def forward_endpoint(request: StoryRequest) -> Dict[str, Any]:
    """
    Forward endpoint that calls the miner's forward() method.
    
    Args:
        request: Story generation request
        
    Returns:
        Response from miner's forward() method
    """
    if miner is None:
        raise HTTPException(status_code=503, detail="Miner not initialized")
    
    try:
        # Create StoryGenerationSynapse from request
        synapse = StoryGenerationSynapse(
            task_type=request.task_type,
            user_input=request.user_input,
            blueprint=request.blueprint,
            characters=request.characters,
            story_arc=request.story_arc,
            chapter_ids=request.chapter_ids
        )
        
        # Call the forward method
        result = await miner.forward(synapse)
        
        # Convert result to dict for JSON response
        return {
            "output_data": result.output_data,
            "generation_time": result.generation_time,
            "miner_version": result.miner_version,
            "model_info": result.model_info,
            "task_type": result.task_type,
            "context": {
                "user_input": request.user_input,
            },
            "protocol_version": result.protocol_version
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("neurons.server:app", host="0.0.0.0", port=8000, reload=True)

