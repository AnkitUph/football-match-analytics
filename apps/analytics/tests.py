from datetime import date

from django.contrib.auth import get_user_model
from django.core.files.base import ContentFile
from django.test import TestCase

from apps.analytics.models import PlayerStatistics
from apps.analytics.services import sync_player_statistics
from apps.matches.models import Match, MatchFiles, MatchGoal, MatchLineup, TrackPlayerIdentification
from apps.players.models import Player
from apps.teams.models import Team

User = get_user_model()


class AnalyticsServicesTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="stats_user",
            email="stats@example.com",
            password="StrongPass!9876",
            is_active=True,
        )
        self.home = Team.objects.create(
            name="Sync Home FC", short_name="SHF", country="England", primary_color="#0033AA"
        )
        self.away = Team.objects.create(
            name="Sync Away FC", short_name="SAF", country="England", primary_color="#AA0000"
        )
        self.match = Match.objects.create(
            uploaded_by=self.user,
            home_team=self.home,
            away_team=self.away,
            match_date=date(2026, 2, 1),
            duration=90,
            status=Match.MatchStatus.COMPLETED,
        )
        self.lineup_player = MatchLineup.objects.create(
            match=self.match,
            team=self.home,
            side=MatchLineup.Side.HOME,
            player_name="Eden Test",
            jersey_number=10,
            position=Player.Position.FORWARD,
            is_starting=True,
        )

    def test_sync_player_statistics_reads_csv_and_goals_and_links_player(self):
        csv_data = (
            "track_id,distance_m,passes_completed,passes_attempted,pass_accuracy,"
            "shots,shots_on_target,xg,top_speed,average_speed,tackles,interceptions,"
            "clearances,dribbles_completed,key_passes,rating\n"
            "42,8450.5,31,36,86.1,4,2,0.74,31.4,8.2,2,1,0,3,2,8.1\n"
        )
        files = MatchFiles.objects.create(match=self.match)
        files.player_stats_csv.save("test_sync_player_stats.csv", ContentFile(csv_data.encode("utf-8")), save=True)

        TrackPlayerIdentification.objects.create(
            match=self.match,
            track_id=42,
            lineup_entry=self.lineup_player,
            is_auto_assigned=False,
        )
        MatchGoal.objects.create(
            match=self.match,
            team=self.home,
            scorer=self.lineup_player,
            is_own_goal=False,
            minute=23,
        )
        # Own goal by same scorer must NOT count toward their personal goal tally
        MatchGoal.objects.create(
            match=self.match,
            team=self.away,
            scorer=self.lineup_player,
            is_own_goal=True,
            minute=70,
        )

        synced = sync_player_statistics(self.match)
        self.assertEqual(synced, 1)

        self.lineup_player.refresh_from_db()
        self.assertIsNotNone(self.lineup_player.player)

        stats = PlayerStatistics.objects.get(match=self.match, player=self.lineup_player.player)
        self.assertAlmostEqual(stats.distance_covered, 8450.5, places=1)
        self.assertEqual(stats.passes_completed, 31)
        self.assertEqual(stats.shots, 4)
        self.assertEqual(stats.goals, 1)
        self.assertAlmostEqual(stats.rating, 8.1, places=1)
