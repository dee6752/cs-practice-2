from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pydantic import ValidationError

class MealItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: Literal["pasta", "rice", "soup",'salad']
    portion_size: Literal['small','regular','large']
    cutlery: Literal[True, False]

zakaz={
    'dish_id':'pasta',
    'portion_size':'large',
    'cutlery':True,
}

zakaz1={
    'dish_id':'salad',
    'portion_size':'regular',
    'cutlery':False,
}

zakaz2={
    'dish_id':'pizza',
    'portion_size':'regular',
    'cutlery':True,
}

zakaz3={
    'dish_id':'soup',
    'portion_size':'huge',
    'cutlery':True,
    'drink':'tea',
}

print(MealItem.model_validate(zakaz).model_dump())
print(MealItem.model_validate(zakaz1).model_dump())
try:
    MealItem.model_validate(zakaz2)
except ValidationError as error:
    for problem in error.errors():
        print(problem["loc"], problem["msg"])
try:
    MealItem.model_validate(zakaz3)
except ValidationError as error:
    for problem in error.errors():
        print(problem["loc"], problem["msg"])
#zakaz2 выводит ошибку как так у нас в списке блюд нет pizza
#zakaz3 выводит ошибку так как размер не входит в список и есть лишний параметр Drinc


Zakazik=MealItem.model_validate(zakaz)
class OrderExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[MealItem]
    needs_clarification: bool
    clarification_question: str | None

Order=OrderExtraction(
    items=[Zakazik],
    needs_clarification = False,
    clarification_question = None,
)
print(type(Order).__name__)
print(type(Order.items[0]).__name__)
print(Order.items[0].dish_id)
print(Order.items[0].portion_size)
print(Order.model_dump())
#Большую пасту с приборами и обычный салат без приборов
Order_1 = OrderExtraction(
    items=[
        MealItem(
            dish_id="pasta",
            portion_size='large',
            cutlery=True,
        ),
        MealItem(
            dish_id="salad",
            portion_size='regular',
            cutlery=False,
        ),
    ],
    needs_clarification=False,
    clarification_question=None,
)
#Принесите что-нибудь лёгкое
Order_2 = OrderExtraction(
    items=[],
    needs_clarification=True,
    clarification_question=(
        "Что вы подразумеваете под лёгким, у нас есть салат и суп."
    ),
)
print(Order_1)
print(Order_2)

import json


schema = OrderExtraction.model_json_schema()
with open("order_schema.json", "w", encoding="utf-8") as file:
    json.dump(schema, file, ensure_ascii=False, indent=2)
print(schema)
# Описание вложенного класса описан '$defs'
# Обязательные параматры описаны в 'enum'
# Допустимые поля описаны в 'required'
# Числовых или строуовых в fil нет
# Запрет дополнительных полей в 'additionalProperties'