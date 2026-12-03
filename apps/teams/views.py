from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render

from .models import Team


def _parse_founded_year(raw_val: str):
    raw_val = (raw_val or "").strip()
    if not raw_val:
        return None
    try:
        year = int(raw_val)
        return year if 1800 <= year <= 2100 else None
    except ValueError:
        return None


@login_required
def create_team(request):
    if request.method == "POST":
        name = request.POST.get("name", "").strip()
        short_name = request.POST.get("short_name", "").strip().upper()
        country = request.POST.get("country", "").strip()
        league = request.POST.get("league", "").strip()
        team_type = request.POST.get("team_type", Team.TeamType.CLUB)
        primary_color = request.POST.get("primary_color", "").strip()
        secondary_color = request.POST.get("secondary_color", "").strip()
        stadium = request.POST.get("stadium", "").strip()
        coach = request.POST.get("coach", "").strip()
        founded_year = _parse_founded_year(request.POST.get("founded_year", ""))
        logo = request.FILES.get("logo")

        if not name or not short_name or not primary_color:
            messages.error(request, "Team name, short name, and primary color are required.")
            return redirect("teams:create")

        if Team.objects.filter(name__iexact=name).exists():
            messages.error(request, "A team with this name already exists.")
            return redirect("teams:create")

        if Team.objects.filter(short_name__iexact=short_name).exists():
            messages.error(request, "A team with this short name already exists.")
            return redirect("teams:create")

        Team.objects.create(
            name=name,
            short_name=short_name,
            country=country,
            league=league or None,
            team_type=team_type,
            primary_color=primary_color,
            secondary_color=secondary_color or None,
            stadium=stadium or None,
            coach=coach or None,
            founded_year=founded_year,
            logo=logo,
        )

        messages.success(request, f"{name} added successfully.")
        return redirect("teams:create")

    editing_team = None
    edit_id = request.GET.get("edit", "").strip()
    if edit_id:
        editing_team = Team.objects.filter(public_id=edit_id).first()

    teams = Team.objects.all().order_by("name")
    return render(
        request,
        "teams/create.html",
        {
            "teams": teams,
            "team_types": Team.TeamType.choices,
            "editing_team": editing_team,
        },
    )


@login_required
def edit_team(request, public_id):
    team = get_object_or_404(Team, public_id=public_id)

    if request.method != "POST":
        return redirect(f"/teams/?edit={team.public_id}")

    name = request.POST.get("name", "").strip()
    short_name = request.POST.get("short_name", "").strip().upper()
    country = request.POST.get("country", "").strip()
    league = request.POST.get("league", "").strip()
    team_type = request.POST.get("team_type", team.team_type)
    primary_color = request.POST.get("primary_color", "").strip()
    secondary_color = request.POST.get("secondary_color", "").strip()
    stadium = request.POST.get("stadium", "").strip()
    coach = request.POST.get("coach", "").strip()
    founded_year = _parse_founded_year(request.POST.get("founded_year", ""))
    logo = request.FILES.get("logo")

    if not name or not short_name or not primary_color:
        messages.error(request, "Team name, short name, and primary color are required.")
        return redirect(f"/teams/?edit={team.public_id}")

    if Team.objects.exclude(pk=team.pk).filter(name__iexact=name).exists():
        messages.error(request, "Another team with this name already exists.")
        return redirect(f"/teams/?edit={team.public_id}")

    if Team.objects.exclude(pk=team.pk).filter(short_name__iexact=short_name).exists():
        messages.error(request, "Another team with this short name already exists.")
        return redirect(f"/teams/?edit={team.public_id}")

    team.name = name
    team.short_name = short_name
    team.country = country
    team.league = league or None
    team.team_type = team_type
    team.primary_color = primary_color
    team.secondary_color = secondary_color or None
    team.stadium = stadium or None
    team.coach = coach or None
    team.founded_year = founded_year
    if logo:
        team.logo = logo
    team.save()

    messages.success(request, f"{team.name} updated successfully.")
    return redirect("teams:create")
