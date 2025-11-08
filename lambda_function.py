import json
import boto3
from decimal import Decimal
import botocore.exceptions

# Initialize AWS clients
dynamodb = boto3.resource('dynamodb')
bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')  # Bedrock region
table = dynamodb.Table('Meals')

def calculate_bmr(height, weight, age, gender):
    """Calculate Basal Metabolic Rate using Harris-Benedict formula."""
    if gender.lower() == 'male':
        return 10 * weight + 6.25 * height - 5 * age + 5
    return 10 * weight + 6.25 * height - 5 * age - 161

def get_meals_from_dynamodb(health_tags, max_calories):
    """Query DynamoDB for meals matching health tags and calorie limit."""
    try:
        response = table.scan()
        meals = response['Items']
        suitable_meals = [
            meal for meal in meals
            if any(tag.lower() in [t.lower() for t in meal.get('HealthTags', [])] for tag in health_tags) or not health_tags
            if Decimal(meal['Calories']) <= max_calories
        ]
        return suitable_meals[:10]  # Limit to 10 meals to reduce Bedrock input size
    except Exception as e:
        print(f"DynamoDB error: {str(e)}")
        return []

def generate_meal_plan_with_claude(calories, meals, user_info, health_conditions):
    """Call Bedrock Claude to generate a personalized meal plan."""
    meal_list = "\n".join([
        f"- {meal['Name']} ({meal['Calories']} kcal, Tags: {', '.join(meal.get('HealthTags', []))})"
        for meal in meals
    ])
    
    prompt = f"""
You are a dietitian creating a daily meal plan for a user with the following details:
- Height: {user_info['height']} cm
- Weight: {user_info['weight']} kg
- Age: {user_info['age']} years
- Gender: {user_info['gender']}
- Health Conditions: {', '.join(health_conditions) or 'None'}
- Daily Calorie Needs: {calories:.0f} kcal
- Activity Level: {user_info['activity_level']}

Available meals:
{meal_list}

Create a meal plan with Breakfast, Lunch, and Dinner. Each meal must:
- Be selected from the available meals or closely align with them.
- Suit the health conditions (e.g., low sugar for diabetes, low sodium for hypertension).
- Total roughly {calories:.0f} kcal across the day (aim for 30-35% per meal).
- Be balanced (include protein, carbs, fats where possible).

Return the plan in JSON format with meal names, calories, and a brief reason for each choice.
Example:
{
  "Breakfast": {"name": "Meal Name", "calories": 400, "reason": "Low sugar, high protein"},
  "Lunch": {"name": "Meal Name", "calories": 500, "reason": "Balanced carbs"},
  "Dinner": {"name": "Meal Name", "calories": 450, "reason": "Low sodium"}
}
"""
    try:
        response = bedrock.invoke_model(
            modelId='anthropic.claude-3-sonnet-20240229-v1:0',
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}]
                    }
                ]
            }),
            contentType='application/json',
            accept='application/json'
        )
        result = json.loads(response['body'].read().decode('utf-8'))
        meal_plan = json.loads(result['content'][0]['text'])
        return meal_plan
    except botocore.exceptions.ClientError as e:
        print(f"Bedrock error: {str(e)}")
        return {
            "Breakfast": {"name": "Error", "calories": 0, "reason": "Failed to generate plan"},
            "Lunch": {"name": "Error", "calories": 0, "reason": "Failed to generate plan"},
            "Dinner": {"name": "Error", "calories": 0, "reason": "Failed to generate plan"}
        }

def lambda_handler(event, context):
    """Main Lambda handler."""
    try:
        # Parse input
        body = json.loads(event['body'])
        height = float(body['height'])
        weight = float(body['weight'])
        age = int(body['age'])
        gender = body['gender']
        health_conditions = body.get('health_conditions', [])
        activity_level = float(body.get('activity_level', 1.2))

        # Calculate caloric needs
        bmr = calculate_bmr(height, weight, age, gender)
        daily_calories = Decimal(bmr * activity_level)

        # Get meals from DynamoDB
        health_tags = [cond.lower() for cond in health_conditions]
        max_calories = daily_calories / 3  # Rough per-meal estimate
        meals = get_meals_from_dynamodb(health_tags, max_calories)

        # Generate meal plan with Claude
        user_info = {
            "height": height,
            "weight": weight,
            "age": age,
            "gender": gender,
            "activity_level": activity_level
        }
        meal_plan = generate_meal_plan_with_claude(float(daily_calories), meals, user_info, health_conditions)

        return {
            "statusCode": 200,
            "body": json.dumps({
                "calories_needed": float(daily_calories),
                "meal_plan": meal_plan
            })
        }
    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }