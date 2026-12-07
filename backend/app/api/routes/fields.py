from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.dynamic_field import DynamicField
from app.schemas.dynamic_field import (
    DynamicFieldCreate,
    DynamicFieldRead,
    DynamicFieldUpdate,
)
from app.services.dynamic_fields import (
    DuplicateFieldNameError,
    InvalidFieldConfigurationError,
    create_field,
    deactivate_field,
    get_field,
    list_fields,
    update_field,
)

router = APIRouter(prefix="/fields", tags=["dynamic fields"])


@router.post("", response_model=DynamicFieldRead, status_code=status.HTTP_201_CREATED)
def create_dynamic_field(
    field_data: DynamicFieldCreate, session: Session = Depends(get_db)
) -> DynamicFieldRead:
    try:
        return create_field(session, field_data)
    except DuplicateFieldNameError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A field with this field_name already exists.",
        ) from error


@router.get("", response_model=list[DynamicFieldRead])
def get_dynamic_fields(
    include_inactive: Annotated[bool, Query()] = False,
    session: Session = Depends(get_db),
) -> list[DynamicField]:
    return list_fields(session, include_inactive=include_inactive)


@router.get("/{field_id}", response_model=DynamicFieldRead)
def get_dynamic_field(
    field_id: int, session: Session = Depends(get_db)
) -> DynamicField:
    field = get_field(session, field_id)
    if field is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Field not found")
    return field


@router.patch("/{field_id}", response_model=DynamicFieldRead)
def patch_dynamic_field(
    field_id: int,
    field_data: DynamicFieldUpdate,
    session: Session = Depends(get_db),
) -> DynamicField:
    try:
        field = update_field(session, field_id, field_data)
    except DuplicateFieldNameError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A field with this field_name already exists.",
        ) from error
    except InvalidFieldConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=error.errors,
        ) from error
    if field is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Field not found")
    return field


@router.delete("/{field_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dynamic_field(field_id: int, session: Session = Depends(get_db)) -> Response:
    if not deactivate_field(session, field_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Field not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)