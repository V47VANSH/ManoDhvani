"""Stored call reports."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query

from manodhvani.api import serialization
from manodhvani.storage import repository
from manodhvani.storage.schema import STATUS_PENDING

router = APIRouter(prefix="/api/call-reports", tags=["reports"])


# Every handler below offloads to a thread: pymongo is synchronous, and a query
# against a slow or unreachable server would otherwise block the event loop and
# with it every live-call WebSocket.


@router.get("")
async def list_all(limit: int = Query(0, ge=0, le=1000)) -> dict:
    docs = await asyncio.to_thread(repository.list_reports, limit=limit)
    return {"reports": [serialization.summary(d) for d in docs]}


@router.get("/urgent")
async def list_urgent(limit: int = Query(0, ge=0, le=1000)) -> dict:
    """Critical and high urgency calls.

    The old version matched the literal string "urgent", which is not one of
    the values the classifier can return, so this always came back empty.
    """
    docs = await asyncio.to_thread(repository.list_reports, urgent_only=True, limit=limit)
    return {"reports": [serialization.summary(d) for d in docs]}


@router.get("/pending")
async def list_pending(limit: int = Query(0, ge=0, le=1000)) -> dict:
    docs = await asyncio.to_thread(repository.list_reports, status=STATUS_PENDING, limit=limit)
    return {"reports": [serialization.summary(d) for d in docs]}


@router.get("/sorted")
async def list_triaged(limit: int = Query(0, ge=0, le=1000)) -> dict:
    """Unattended first, then most urgent, then newest."""
    docs = await asyncio.to_thread(repository.list_reports_triaged, limit)
    return {"reports": [serialization.summary(d) for d in docs]}


# Declared after the literal paths above so "/urgent" is not captured as a
# call_sid. FastAPI matches routes in declaration order.
@router.get("/{call_sid}/full")
async def get_full(call_sid: str, include_media: bool = True) -> dict:
    doc = await asyncio.to_thread(repository.get_report, call_sid)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"No report for call_sid {call_sid!r}")
    return await asyncio.to_thread(serialization.full, doc, include_media=include_media)


@router.get("/{call_sid}")
async def get_summary(call_sid: str) -> dict:
    doc = await asyncio.to_thread(repository.get_report, call_sid)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"No report for call_sid {call_sid!r}")
    return serialization.summary(doc)


@router.post("/{call_sid}/attend")
async def attend(call_sid: str, attended_by: str = Query(..., min_length=1)) -> dict:
    """Claim a call, so it drops out of the pending queue."""
    doc = await asyncio.to_thread(repository.mark_attended, call_sid, attended_by)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"No report for call_sid {call_sid!r}")
    return serialization.summary(doc)
