package coderd

import (
	"context"
	"testing"

	"github.com/google/uuid"
	"github.com/lib/pq"
	"github.com/stretchr/testify/require"
	"go.uber.org/mock/gomock"
	"golang.org/x/xerrors"

	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/database/dbmock"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/testutil"
)

func TestInsertTemplateVersion(t *testing.T) {
	t.Parallel()

	type insertResult struct {
		rows int64
		err  error
	}
	dbErr := xerrors.New("database unavailable")
	otherUniqueErr := &pq.Error{Code: "23505", Constraint: "template_versions_pkey"}
	for _, tt := range []struct {
		name      string
		inputName string
		results   []insertResult
		wantNames []string
		wantErr   error
	}{
		{
			name:      "GeneratedNameSuccess",
			results:   []insertResult{{rows: 1}},
			wantNames: []string{"first"},
		},
		{
			name:      "GeneratedNameCollisionThenSuccess",
			results:   []insertResult{{}, {rows: 1}},
			wantNames: []string{"first", "second"},
		},
		{
			name:      "GeneratedNameSuccessOnLastAttempt",
			results:   []insertResult{{}, {}, {rows: 1}},
			wantNames: []string{"first", "second", "third"},
		},
		{
			name:      "GeneratedNameExhausted",
			results:   []insertResult{{}, {}, {}},
			wantNames: []string{"first", "second", "third"},
			wantErr:   errTemplateVersionNameConflict,
		},
		{
			name:      "GeneratedNameOtherError",
			results:   []insertResult{{err: dbErr}},
			wantNames: []string{"first"},
			wantErr:   dbErr,
		},
		{
			name:      "GeneratedNameOtherUniqueConstraint",
			results:   []insertResult{{err: otherUniqueErr}},
			wantNames: []string{"first"},
			wantErr:   otherUniqueErr,
		},
		{
			name:      "GeneratedNameErrorAfterCollision",
			results:   []insertResult{{}, {err: dbErr}},
			wantNames: []string{"first", "second"},
			wantErr:   dbErr,
		},
		{
			name:      "ExplicitNameSuccess",
			inputName: "release",
			results:   []insertResult{{rows: 1}},
			wantNames: []string{"release"},
		},
		{
			name:      "ExplicitNameCollision",
			inputName: "release",
			results:   []insertResult{{}},
			wantNames: []string{"release"},
			wantErr:   errTemplateVersionNameConflict,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			db := dbmock.NewMockStore(gomock.NewController(t))
			jobID := uuid.New()
			db.EXPECT().InsertProvisionerJob(ctx, gomock.Any()).Return(database.ProvisionerJob{ID: jobID}, nil)
			db.EXPECT().GetProvisionerDaemonsByOrganization(gomock.Any(), gomock.Any()).Return(nil, nil)

			var names []string
			var versionID uuid.UUID
			db.EXPECT().InsertTemplateVersionIfNameUnused(ctx, gomock.Any()).Times(len(tt.results)).DoAndReturn(
				func(_ context.Context, arg database.InsertTemplateVersionIfNameUnusedParams) (int64, error) {
					if len(names) == 0 {
						versionID = arg.ID
					}
					require.Equal(t, versionID, arg.ID)
					require.Equal(t, jobID, arg.JobID)
					result := tt.results[len(names)]
					names = append(names, arg.Name)
					return result.rows, result.err
				},
			)
			if tt.wantErr == nil {
				db.EXPECT().GetTemplateVersionByID(ctx, gomock.Any()).DoAndReturn(
					func(_ context.Context, id uuid.UUID) (database.TemplateVersion, error) {
						require.Equal(t, versionID, id)
						return database.TemplateVersion{}, nil
					},
				)
			}

			generated := 0
			nameGenerator := func(string) string {
				candidates := []string{"first", "second", "third"}
				require.Less(t, generated, len(candidates))
				name := candidates[generated]
				generated++
				return name
			}
			req := codersdk.CreateTemplateVersionRequest{
				Name:       tt.inputName,
				TemplateID: uuid.New(),
			}
			_, _, _, err := insertTemplateVersion(
				ctx, db, testutil.Logger(t), uuid.New(), uuid.New(), uuid.New(), &req, nil, nameGenerator,
			)
			if tt.wantErr != nil {
				require.ErrorIs(t, err, tt.wantErr)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, tt.wantNames, names)
			require.Equal(t, tt.wantNames[len(tt.wantNames)-1], req.Name)
			if tt.inputName == "" {
				require.Equal(t, len(tt.wantNames), generated)
			} else {
				require.Zero(t, generated)
			}
		})
	}
}
