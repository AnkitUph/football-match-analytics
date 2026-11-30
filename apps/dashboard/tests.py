from datetime import date

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from apps.matches.models import Match
from apps.teams.models import Team

User = get_user_model()


class DashboardViewsTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="dash_user",
            email="dash@example.com",
            password="StrongPass!9876",
            is_active=True,
        )
        self.other_user = User.objects.create_user(
            username="other_user",
            email="other@example.com",
            password="StrongPass!9876",
            is_active=True,
        )
        self.home = Team.objects.create(
            name="Dash Home FC", short_name="DHF", country="England", primary_color="#0033AA"
        )
        self.away = Team.objects.create(
            name="Dash Away FC", short_name="DAF", country="England", primary_color="#AA0000"
        )

    def test_dashboard_redirects_anonymous_user(self):
        resp = self.client.get(reverse("dashboard:index"))
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/accounts/login/", resp["Location"])

    def test_dashboard_shows_user_match_status_counts(self):
        Match.objects.create(
            uploaded_by=self.user,
            home_team=self.home,
            away_team=self.away,
            match_date=date(2026, 1, 10),
            status=Match.MatchStatus.COMPLETED,
        )
        Match.objects.create(
            uploaded_by=self.user,
            home_team=self.home,
            away_team=self.away,
            match_date=date(2026, 1, 12),
            status=Match.MatchStatus.PENDING,
        )
        # Other user's match should not be counted
        Match.objects.create(
            uploaded_by=self.other_user,
            home_team=self.home,
            away_team=self.away,
            match_date=date(2026, 1, 14),
            status=Match.MatchStatus.FAILED,
        )

        self.client.force_login(self.user)
        resp = self.client.get(reverse("dashboard:index"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.context["total_matches"], 2)
        self.assertEqual(resp.context["completed_matches"], 1)
        self.assertEqual(resp.context["pending_matches"], 1)
        self.assertEqual(resp.context["failed_matches"], 0)
