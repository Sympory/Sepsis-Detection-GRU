"""HTTP uçları, konularına göre Flask Blueprint'ler hâlinde."""

import notifications
import shifts
from routes import admin, alarms, auth, patients, system

ALL_BLUEPRINTS = (system.bp, auth.bp, patients.bp, alarms.bp, admin.bp, notifications.bp, shifts.bp)
