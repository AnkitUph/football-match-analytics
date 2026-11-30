from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from apps.teams.models import Team

User = get_user_model()


class TeamsViewsTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="team_mgr",
            email="team_mgr@example.com",
            password="StrongPass!9876",
            is_active=True,
        )
        self.client.force_login(self.user)

    def test_create_team_page_renders(self):
        resp = self.client.get(reverse("teams:create"))
        self.assertEqual(resp.status_code, 200)

    def test_create_team_success_and_duplicate_rejection(self):
        payload = {
            "name": "Test Athletic",
            "short_name": "tat",
            "country": "Spain",
            "league": "La Liga",
            "team_type": Team.TeamType.CLUB,
            "primary_color": "#FF2200",
            "secondary_color": "#FFFFFF",
        }
        resp = self.client.post(reverse("teams:create"), payload)
        self.assertEqual(resp.status_code, 302)
        team = Team.objects.get(name="Test Athletic")
        self.assertEqual(team.short_name, "TAT")

        # Duplicate name should not create a second team
        resp_dup = self.client.post(reverse("teams:create"), payload)
        self.assertEqual(resp_dup.status_code, 302)
        self.assertEqual(Team.objects.filter(name="Test Athletic").count(), 1)

    def test_create_team_requires_mandatory_fields(self):
        resp = self.client.post(
            reverse("teams:create"),
            {"name": "", "short_name": "ABC", "primary_color": "#000000"},
        )
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(Team.objects.count(), 0)
